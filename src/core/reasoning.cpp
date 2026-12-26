#include "core/reasoning.h"

#include "core/dialect.h"
#include "core/markers.h"
#include "util/text.h"

#include <cctype>
#include <iterator>
#include <vector>

namespace lgc {
namespace {
// the think blocks a model may open itself: Qwen's, Cydonia 24B's (Mistral
// Small 3.2) and the Magistral tunes'
struct ThinkTags {
    std::string_view open, close;
};
constexpr ThinkTags kTags[] = {{markers::kThinkOpen, markers::kThinkClose},
                               {markers::kThinkOpenAngle, markers::kThinkCloseAngle},
                               {markers::kThinkOpenSquare, markers::kThinkCloseSquare},
                               {markers::kGemmaThoughtOpen, markers::kGemmaThoughtClose},
                               {markers::kInkThinkOpen, markers::kInkEndMessage},
                               {markers::kHarmonyAnalysisOpen, markers::kHarmonyEnd},
                               {markers::kMuseSelfOpen, markers::kMuseEom}};

// The slice of kTags a dialect honours: the Qwen pair alone, the Qwen pair and
// the Mistral pairs, or Gemma 4's channel alone (a Gemma model's answer that
// merely starts with the Qwen pair's text stays content).
struct TagRange {
    size_t begin, count;
    const ThinkTags& operator[](size_t i) const { return kTags[begin + i]; }
};
TagRange tag_range(ChatDialect d) {
    switch (d.kind) {
        case ChatDialect::Extended: return {0, 3};
        case ChatDialect::Gemma4: return {3, 1};
        case ChatDialect::Inkling: return {4, 1};
        // Harmony's own slice: only its analysis pair. An answer that merely carries Qwen
        // text stays content, as for Gemma 4 and Inkling.
        case ChatDialect::Harmony: return {5, 1};
        // Muse Glimmer's own slice: only its to=self reasoning block and message closer.
        case ChatDialect::MuseGlimmer: return {6, 1};
        // Dory 2.0 (and Dory1.0's identical template): the plain Qwen think pair.
        case ChatDialect::Dory2: return {0, 1};
        // Neutral: the Qwen pair's ids decide a block where the vocabulary holds them as one
        // token each; the text rule is absent (a "runs" model's tags are not guessed at).
        case ChatDialect::Neutral: return {0, 0};
        default: return {0, 1};
    }
}
// the pair whose opener starts `lead`, or nullptr
const ThinkTags* opened_by(std::string_view lead, ChatDialect d) {
    const TagRange r = tag_range(d);
    for (size_t i = 0; i < r.count; ++i)
        if (lead.substr(0, r[i].open.size()) == r[i].open) return &r[i];
    return nullptr;
}
// `lead` could still grow into an opener
bool could_open(std::string_view lead, ChatDialect d) {
    const TagRange r = tag_range(d);
    for (size_t i = 0; i < r.count; ++i)
        if (lead.size() < r[i].open.size() && r[i].open.substr(0, lead.size()) == lead) return true;
    return false;
}

// The pairs as owning strings, for callers outside this file. Same table, so
// the mask and the split cannot disagree about what a block looks like.
std::vector<std::pair<std::string, std::string>> build_pairs(ChatDialect d) {
    std::vector<std::pair<std::string, std::string>> out;
    const TagRange r = tag_range(d);
    for (size_t i = 0; i < r.count; ++i) out.emplace_back(std::string(r[i].open), std::string(r[i].close));
    return out;
}

std::string_view strip_edge_newlines(std::string_view s) {
    while (!s.empty() && s.front() == '\n') s.remove_prefix(1);
    while (!s.empty() && s.back() == '\n') s.remove_suffix(1);
    return s;
}
std::string_view strip_leading_newlines(std::string_view s) {
    while (!s.empty() && s.front() == '\n') s.remove_prefix(1);
    return s;
}

// The whole-text form (a vocabulary with no tag ids: the text rule throughout): every closer at the lead goes, with the pad before it.
std::string_view drop_repeated_closers(std::string_view s, ChatDialect d, bool& dropped) {
    const TagRange r = tag_range(d);
    for (bool hit = true; hit;) {
        hit = false;
        const std::string_view lead = lead_of(s);
        for (size_t i = 0; i < r.count && !hit; ++i) {
            if (lead.substr(0, r[i].close.size()) != r[i].close) continue;
            s       = lead.substr(r[i].close.size());
            hit     = true;
            dropped = true;
        }
    }
    return s;
}
}  // namespace

LeadState repeated_closer_step(std::string& buf, std::string_view piece, int token_id,
                               const std::vector<std::string>& closers,
                               const std::vector<std::pair<int, int>>& ids, bool& dropped) {
    auto has_id = [&](size_t i) { return i < ids.size() && ids[i].second >= 0; };
    if (token_id >= 0 && lead_of(buf).empty()) {
        for (size_t i = 0; i < closers.size(); ++i) {
            if (!has_id(i) || ids[i].second != token_id) continue;
            buf.clear();   // the closer token and the layout before it
            dropped = true;
            return LeadState::Hold;
        }
    }
    buf += piece;
    for (;;) {
        const std::string_view lead = lead_of(buf);
        if (lead.empty()) return LeadState::Hold;
        bool hit = false, loomed = false;
        for (size_t i = 0; i < closers.size() && !hit; ++i) {
            if (has_id(i)) continue;   // decided by its id alone
            const std::string_view c = closers[i];
            if (lead.substr(0, c.size()) == c) {
                buf.erase(0, buf.size() - lead.size() + c.size());
                dropped = hit = true;
            } else if (lead.size() < c.size() && c.substr(0, lead.size()) == lead) {
                loomed = true;
            }
        }
        if (!hit) return loomed ? LeadState::Hold : LeadState::Answer;
    }
}

// One helper, two callers: split_reasoning below and the sampler's
// think-block mask both strip the lead this way, so they cannot
// disagree about where a self-opened block starts.
std::string_view lead_of(std::string_view s) {
    while (!s.empty() && (s.front() == '\n' || s.front() == ' ')) s.remove_prefix(1);
    return s;
}

const std::vector<std::pair<std::string, std::string>>& think_tag_pairs(ChatDialect dialect) {
    // Built once per shape and handed out by reference: a caller that needs a
    // tag asks for it here rather than writing one.
    static const std::vector<std::pair<std::string, std::string>> all   = build_pairs(ChatDialect::Extended);
    static const std::vector<std::pair<std::string, std::string>> qwen  = build_pairs(ChatDialect::Qwen);
    static const std::vector<std::pair<std::string, std::string>> gemma = build_pairs(ChatDialect::Gemma4);
    static const std::vector<std::pair<std::string, std::string>> inkling = build_pairs(ChatDialect::Inkling);
    static const std::vector<std::pair<std::string, std::string>> harmony = build_pairs(ChatDialect::Harmony);
    static const std::vector<std::pair<std::string, std::string>> muse_glimmer = build_pairs(ChatDialect::MuseGlimmer);
    // Neutral keeps the Qwen pair for the id table, while its text range is empty.
    static const std::vector<std::pair<std::string, std::string>> neutral = build_pairs(ChatDialect::Qwen);
    switch (dialect.kind) {
        case ChatDialect::Extended: return all;
        case ChatDialect::Gemma4: return gemma;
        case ChatDialect::Inkling: return inkling;
        case ChatDialect::Harmony: return harmony;
        case ChatDialect::MuseGlimmer: return muse_glimmer;
        case ChatDialect::Dory2: return qwen;
        case ChatDialect::Neutral: return neutral;
        default: return qwen;
    }
}

ReasoningSplit split_reasoning(std::string_view raw, ThinkStart start, ChatDialect dialect) {
    ReasoningSplit out;
    if (dialect.neutral()) {
        // no text scan: the neutral dialect splits only by single-token ids (the token path);
        // a text-only caller gets the bytes as they came
        out.content = std::string(raw);
        return out;
    }
    if (dialect.inkling() || dialect.harmony() || dialect.muse_glimmer()) {
        // The framed-block form: one streamer pass over the whole text, so the
        // streaming and non-streaming paths cannot disagree. A reply that never
        // opened a thinking block has content only, and no block is closed.
        ReasoningStreamer streamer(start, dialect);
        const ReasoningStreamer::Step step = streamer.push(raw);
        const ReasoningStreamer::Step tail = streamer.flush();
        out.reasoning = std::string(strip_edge_newlines(step.reasoning + tail.reasoning));
        out.content   = step.content + tail.content;
        out.closed    = streamer.closed();
        return out;
    }
    std::string_view body  = raw;
    std::string_view close = tag_range(dialect)[0].close;   // the template opened it: this dialect's first pair
    if (!start.open()) {
        // The template closed the block: a closer the model repeats at the
        // lead is the template's, and goes with the layout after it.
        bool dropped = false;
        if (start.closed()) raw = drop_repeated_closers(raw, dialect, dropped);
        const std::string_view lead = lead_of(raw);
        const ThinkTags*       tags = opened_by(lead, dialect);
        if (tags == nullptr) {
            out.content = std::string(dropped ? strip_leading_newlines(raw) : raw);
            return out;
        }
        body  = lead.substr(tags->open.size());
        close = tags->close;
    }
    const size_t at = body.find(close);
    if (at == std::string_view::npos) {
        // Never left the block (a length stop, typically): all of it is
        // reasoning, and there is no answer to give.
        out.reasoning = std::string(strip_edge_newlines(body));
        return out;
    }
    out.closed    = true;
    out.reasoning = std::string(strip_edge_newlines(body.substr(0, at)));
    bool repeated = false;   // a closer repeated at the answer's lead is layout too
    out.content   = std::string(
        strip_leading_newlines(drop_repeated_closers(body.substr(at + close.size()), dialect, repeated)));
    return out;
}

ReasoningSplit split_reasoning_tokens(const std::vector<std::pair<std::string, int>>& pieces,
                                      ThinkStart start, ChatDialect dialect,
                                      const std::vector<std::pair<int, int>>& open_close_ids) {
    // One implementation with the streaming path: run the streamer over the
    // same sequence and concatenate its steps. A spelled closer stays reasoning
    // and the special-token closer closes the block in both, by construction.
    ReasoningStreamer streamer(start, dialect, open_close_ids);
    ReasoningSplit    out;
    for (const auto& [piece, id] : pieces) {
        const ReasoningStreamer::Step step = streamer.push(piece, id);
        out.reasoning += step.reasoning;
        out.content   += step.content;
    }
    const ReasoningStreamer::Step tail = streamer.flush();
    out.reasoning += tail.reasoning;
    out.content   += tail.content;
    out.closed = streamer.closed();
    // The text split's edges: the line breaks around the tags are layout, not
    // reasoning or answer. The streamer cannot drop them (they arrive as their
    // own pieces after the step that closed the block); the whole text can.
    // A reply with no block keeps its content as generated, as the text split
    // does.
    out.reasoning = std::string(strip_edge_newlines(out.reasoning));
    if (out.closed) out.content = std::string(strip_leading_newlines(out.content));
    return out;
}

ReasoningStreamer::ReasoningStreamer(ThinkStart start, ChatDialect dialect,
                                     const std::vector<std::pair<int, int>>& open_close_ids)
    : in_reasoning_(start.open()), undecided_(!start.open()), dialect_(dialect), ids_(open_close_ids) {
    after_close_ = start.closed();
    // the neutral dialect has no text tags: only the vocabulary's single-token ids decide
    // a block, so neither a text closer list nor a text close tag is armed
    const bool neutral = dialect_.neutral();
    if (!neutral) {
        for (const auto& pair : think_tag_pairs(dialect_)) closers_.push_back(pair.second);
        // a template-opened block closes on this dialect's first pair, not the Qwen one
        close_ = tag_range(dialect_)[0].close;
    } else {
        close_ = {};
    }
    // A template-opened block: its closer is the first pair's close id when the
    // vocabulary spells it as one token; -1 keeps the text fallback.
    if (in_reasoning_ && !ids_.empty() && ids_.front().second >= 0) close_id_ = ids_.front().second;
    if (dialect_.inkling() && !ids_.empty() && ids_.front().second >= 0) close_id_ = ids_.front().second;
    // Harmony shares one closer across all its channel blocks, so the stream uses it for every
    // block it opens, not only a template-opened one (there is none: the model opens analysis).
    if ((dialect_.harmony() || dialect_.muse_glimmer()) && !ids_.empty() && ids_.front().second >= 0)
        close_id_ = ids_.front().second;
}

// The answer's lead after the block closed: layout and a repeated closer are
// held and dropped, the first byte of the answer releases the rest (its
// leading line breaks dropped, as the whole-text split drops them).
ReasoningStreamer::Step ReasoningStreamer::lead_after_close_(std::string_view piece, int token_id) {
    Step step;
    bool dropped = false;
    if (repeated_closer_step(buffer_, piece, token_id, closers_, ids_, dropped) == LeadState::Hold) return step;
    step.content = std::string(strip_leading_newlines(buffer_));
    buffer_.clear();
    content_start_ = false;
    return step;
}

TokenField ReasoningStreamer::field_for(int token_id) const {
    if (in_reasoning_) return TokenField::Reasoning;
    if (undecided_ && token_id >= 0) {
        for (const auto& pair : ids_)
            if (pair.first == token_id) return TokenField::Reasoning;
    }
    return TokenField::Text;
}

ReasoningStreamer::Step ReasoningStreamer::push(std::string_view piece, int token_id) {
    if (dialect_.inkling()) return ink_push(piece, token_id);
    if (dialect_.harmony()) return hm_push(piece, token_id);
    if (dialect_.muse_glimmer()) return mg_push(piece, token_id);
    Step step;
    if (undecided_) {
        // The model opened the block itself, as one special token: that id
        // opens it and pairs with its own closer. The whole piece is the
        // marker, so none of its text is output.
        for (size_t i = 0; token_id >= 0 && i < ids_.size(); ++i) {
            if (ids_[i].first != token_id) continue;
            undecided_    = false;
            in_reasoning_ = true;
            close_id_     = ids_[i].second;
            buffer_.clear();
            return step;
        }
        // The template closed an empty block: a closer at the lead is that
        // closer repeated (repeated_closer_step: its token after nothing but
        // layout, or for an id-less pair its text, also across pieces). It is
        // dropped with the layout around it; the opener rule below then runs on
        // what follows, exactly as the sampler's tracker does.
        if (after_close_) {
            bool dropped = false;
            const LeadState l = repeated_closer_step(buffer_, piece, token_id, closers_, ids_, dropped);
            if (dropped) drop_newlines_ = true;
            if (l == LeadState::Hold) return step;
            after_close_ = false;
            piece        = {};   // already in buffer_
        }
        // Not opened by the template. Hold the first bytes until they either
        // spell an opener or cannot: anything else is plain content. Only a
        // pair whose opener has no id takes part in the text rule; a pair with
        // an id is decided by that id alone.
        buffer_ += piece;
        const std::string_view lead = lead_of(buffer_);
        const TagRange         range = tag_range(dialect_);
        const ThinkTags*       tags = nullptr;
        size_t                 tag_i = 0;
        for (size_t i = 0; i < range.count; ++i) {
            if (i < ids_.size() && ids_[i].first >= 0) continue;
            if (lead.substr(0, range[i].open.size()) == range[i].open) {
                tags  = &range[i];
                tag_i = i;
                break;
            }
        }
        if (tags == nullptr) {
            bool loomed = false;
            for (size_t i = 0; i < range.count; ++i) {
                if (i < ids_.size() && ids_[i].first >= 0) continue;
                if (could_open(lead, dialect_) && lead.size() < range[i].open.size()
                    && range[i].open.substr(0, lead.size()) == lead)
                    loomed = true;
            }
            // Only layout so far (an empty lead): an opener token may still
            // come, exactly as the sampler's mask stays undecided on it.
            if (loomed || lead.empty()) return step;   // could still be a tag
            undecided_ = false;
            step.content = drop_newlines_ ? std::string(strip_leading_newlines(buffer_)) : buffer_;
            buffer_.clear();
            return step;
        }
        undecided_    = false;
        in_reasoning_ = true;
        close_        = tags->close;
        close_id_     = tag_i < ids_.size() ? ids_[tag_i].second : -1;
        std::string rest(lead.substr(tags->open.size()));
        buffer_.clear();
        return push(rest, -1);
    }
    if (!in_reasoning_) {
        // The line breaks between the closer and the answer are layout, not
        // answer: the non-streaming split (the reference) drops them, so the
        // stream drops them too -- otherwise the two paths disagree on the same
        // token stream. A closer repeated there is dropped the same way.
        if (content_start_) return lead_after_close_(piece, token_id);
        step.content = std::string(piece);
        return step;
    }
    // The block is open. With a closer id known, only that id closes it: no
    // text is scanned, so a closer spelled from ordinary tokens stays
    // reasoning.
    if (close_id_ >= 0) {
        if (token_id == close_id_) {
            in_reasoning_ = false;
            closed_       = true;
            content_start_ = true;
            buffer_.clear();
            return step;   // the closer's piece is the marker, not content
        }
        step.reasoning = std::string(piece);
        return step;
    }
    buffer_ += piece;
    const size_t at = buffer_.find(close_);
    if (at == std::string::npos) {
        // Emit what cannot be part of a straddling close tag.
        const size_t hold = text::partial_stop_suffix(buffer_, close_);
        const size_t safe = buffer_.size() - hold;
        step.reasoning = buffer_.substr(0, safe);
        buffer_.erase(0, safe);
        return step;
    }
    step.reasoning = buffer_.substr(0, at);
    const std::string rest = buffer_.substr(at + close_.size());
    buffer_.clear();
    in_reasoning_  = false;
    content_start_ = true;
    step.content   = lead_after_close_(rest, -1).content;
    return step;
}

namespace {
bool ink_starts(std::string_view s, std::string_view m) {
    return s.size() >= m.size() && s.substr(0, m.size()) == m;
}
bool ink_prefix(std::string_view s, std::string_view m) {
    return s.size() < m.size() && m.substr(0, s.size()) == s;
}
// The layout between a block's closer and the next one, dropped as lead_of
// drops it before a block or an answer.
void ink_drop_lead(std::string& s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == '\n' || s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) ++i;
    s.erase(0, i);
}
}  // namespace

ReasoningStreamer::Step ReasoningStreamer::ink_push(std::string_view piece, int token_id) {
    Step step;
    // Thinking with a known closer id: only that token closes, as everywhere
    // else, so a closer spelled from ordinary tokens stays reasoning.
    if (ink_stage_ == InkStage::Thinking && close_id_ >= 0 && token_id == close_id_) {
        ink_buf_.clear();
        in_reasoning_ = false;
        closed_       = true;
        ink_stage_    = InkStage::AfterEnd;
        return step;
    }
    ink_buf_.append(piece);
    for (;;) {
        if (ink_buf_.empty() && ink_stage_ != InkStage::Thinking) return step;
        switch (ink_stage_) {
            case InkStage::Lead: {
                if (ink_starts(ink_buf_, markers::kInkMessageModel)) {
                    ink_buf_.erase(0, markers::kInkMessageModel.size());
                    ink_stage_ = InkStage::NeedKind;
                    continue;
                }
                if (ink_starts(ink_buf_, markers::kInkContentThink)) {
                    ink_buf_.erase(0, markers::kInkContentThink.size());
                    in_reasoning_ = true;
                    ink_stage_    = InkStage::Thinking;
                    continue;
                }
                if (ink_starts(ink_buf_, markers::kInkContentText)) {
                    ink_buf_.erase(0, markers::kInkContentText.size());
                    ink_stage_ = InkStage::Answer;
                    continue;
                }
                if (ink_prefix(ink_buf_, markers::kInkMessageModel) ||
                    ink_prefix(ink_buf_, markers::kInkContentThink) ||
                    ink_prefix(ink_buf_, markers::kInkContentText))
                    return step;
                // Plain content with no framing at all.
                ink_stage_ = InkStage::Answer;
                continue;
            }
            case InkStage::NeedKind: {
                if (ink_starts(ink_buf_, markers::kInkContentThink)) {
                    ink_buf_.erase(0, markers::kInkContentThink.size());
                    in_reasoning_ = true;
                    ink_stage_    = InkStage::Thinking;
                    continue;
                }
                if (ink_starts(ink_buf_, markers::kInkContentText)) {
                    ink_buf_.erase(0, markers::kInkContentText.size());
                    ink_stage_ = InkStage::Answer;
                    continue;
                }
                if (ink_prefix(ink_buf_, markers::kInkContentThink) ||
                    ink_prefix(ink_buf_, markers::kInkContentText))
                    return step;
                // Not an answer marker: this header introduced a tool call. The
                // header goes out with the block, for the parser to find.
                step.content = std::string(markers::kInkMessageModel) + ink_buf_;
                ink_buf_.clear();
                ink_stage_ = InkStage::Tail;
                return step;
            }
            case InkStage::Thinking: {
                if (!ink_buf_.empty()) {
                    if (close_id_ >= 0) {
                        // The closer is a special token; text is not scanned.
                        step.reasoning += ink_buf_;
                        ink_buf_.clear();
                        return step;
                    }
                    const size_t at = ink_buf_.find(markers::kInkEndMessage);
                    if (at != std::string::npos) {
                        step.reasoning += ink_buf_.substr(0, at);
                        ink_buf_.erase(0, at + markers::kInkEndMessage.size());
                        in_reasoning_ = false;
                        closed_       = true;
                        ink_stage_    = InkStage::AfterEnd;
                        continue;
                    }
                    const size_t hold = text::partial_stop_suffix(ink_buf_, markers::kInkEndMessage);
                    const size_t safe = ink_buf_.size() - hold;
                    step.reasoning += ink_buf_.substr(0, safe);
                    ink_buf_.erase(0, safe);
                }
                return step;
            }
            case InkStage::AfterEnd: {
                ink_drop_lead(ink_buf_);
                if (ink_buf_.empty()) return step;
                if (ink_starts(ink_buf_, markers::kInkModelEnd)) {
                    ink_buf_.clear();
                    return step;
                }
                if (ink_starts(ink_buf_, markers::kInkMessageModel)) {
                    ink_buf_.erase(0, markers::kInkMessageModel.size());
                    ink_stage_ = InkStage::NeedKind;
                    continue;
                }
                if (ink_starts(ink_buf_, markers::kInkContentThink)) {
                    ink_buf_.erase(0, markers::kInkContentThink.size());
                    in_reasoning_ = true;
                    ink_stage_    = InkStage::Thinking;
                    continue;
                }
                if (ink_starts(ink_buf_, markers::kInkContentText)) {
                    ink_buf_.erase(0, markers::kInkContentText.size());
                    ink_stage_ = InkStage::Answer;
                    continue;
                }
                if (ink_prefix(ink_buf_, markers::kInkMessageModel) ||
                    ink_prefix(ink_buf_, markers::kInkContentThink) ||
                    ink_prefix(ink_buf_, markers::kInkContentText) ||
                    ink_prefix(ink_buf_, markers::kInkModelEnd))
                    return step;
                ink_stage_ = InkStage::Answer;
                continue;
            }
            case InkStage::Answer: {
                if (!ink_buf_.empty()) {
                    const size_t eos = ink_buf_.find(markers::kInkModelEnd);
                    const size_t end = ink_buf_.find(markers::kInkEndMessage);
                    if (eos != std::string::npos && (end == std::string::npos || eos < end)) {
                        step.content += ink_buf_.substr(0, eos);
                        ink_buf_.clear();
                        return step;
                    }
                    if (end != std::string::npos) {
                        step.content += ink_buf_.substr(0, end);
                        ink_buf_.erase(0, end + markers::kInkEndMessage.size());
                        ink_stage_ = InkStage::AfterEnd;
                        continue;
                    }
                    size_t hold = text::partial_stop_suffix(ink_buf_, markers::kInkEndMessage);
                    hold = std::max(hold, text::partial_stop_suffix(ink_buf_, markers::kInkModelEnd));
                    const size_t safe = ink_buf_.size() - hold;
                    step.content += ink_buf_.substr(0, safe);
                    ink_buf_.erase(0, safe);
                }
                return step;
            }
            case InkStage::Tail: {
                const size_t eos = ink_buf_.find(markers::kInkModelEnd);
                if (eos != std::string::npos) {
                    step.content += ink_buf_.substr(0, eos);
                    ink_buf_.clear();
                    return step;
                }
                // A call block is handed out whole (the parser needs it); hold
                // only a partial model-end marker, which a text-fallback token
                // stream may split. The tool parser gets the bytes when it has
                // them.
                const size_t hold = text::partial_stop_suffix(ink_buf_, markers::kInkModelEnd);
                const size_t safe = ink_buf_.size() - hold;
                step.content += ink_buf_.substr(0, safe);
                ink_buf_.erase(0, safe);
                return step;
            }
        }
    }
}

ReasoningStreamer::Step ReasoningStreamer::ink_flush() {
    Step step;
    switch (ink_stage_) {
        case InkStage::Thinking: step.reasoning = ink_buf_; break;
        case InkStage::NeedKind:
            // The turn ended right after a header: keep what arrived rather
            // than dropping it, as the tool parser keeps an unterminated block.
            step.content = std::string(markers::kInkMessageModel) + ink_buf_;
            break;
        case InkStage::AfterEnd: {
            ink_drop_lead(ink_buf_);
            const size_t eos = ink_buf_.find(markers::kInkModelEnd);
            step.content = eos == std::string::npos ? ink_buf_ : ink_buf_.substr(0, eos);
            break;
        }
        default: step.content = ink_buf_; break;
    }
    ink_buf_.clear();
    return step;
}

// A Harmony header may still be arriving: the buffer is (part of) a framing marker or
// (part of) a channel name, and nothing in it rules a header out. The name may carry a
// recipient and a reply type before the content marker, so the rest of a begun header is
// checked against the characters a header is made of.
bool hm_may_open(const std::string& buf) {
    std::string_view b(buf);
    for (const std::string_view m : {markers::kHarmonyStart, markers::kHarmonyChannel,
                                     markers::kHarmonyMessage, markers::kHarmonyConstrain})
        if (ink_prefix(b, m) || ink_starts(b, m)) return true;   // framing begun or on its way
    std::string_view rest;
    bool             named = false;
    for (const std::string_view n
         : {markers::kHarmonyChannelAnalysis, markers::kHarmonyChannelFinal,
            markers::kHarmonyChannelCommentary}) {
        if (ink_prefix(b, n)) return true;   // the name itself is still arriving
        if (ink_starts(b, n)) { rest = b.substr(n.size()), named = true; break; }
    }
    if (!named) return false;
    if (rest.size() > 128) return false;   // a recipient longer than any real function name
    for (const char c : rest)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-'
              || c == ':' || c == '=' || c == ' ' || c == '\t' || c == '<' || c == '>'))
            return false;   // ordinary text follows the name: it was not a header
    return true;
}

ReasoningStreamer::Step ReasoningStreamer::hm_push(std::string_view piece, int token_id) {
    Step step;
    // A block with a known closer id: only that special token ends it, so a
    // closer spelled from ordinary tokens stays inside it, as everywhere else.
    // A reasoning or content block drops the closer (it is framing); a call
    // block keeps it, whole, for the tool-call parser.
    if (close_id_ >= 0 && token_id == close_id_) {
        // A closer outside a block is framing between blocks (the template's own, or the
        // one that ends a turn with no block): it is neither reasoning nor answer.
        if (hm_stage_ == HmStage::Header) { hm_buf_.clear(); return step; }
        if (hm_stage_ == HmStage::Plain) { hm_buf_.clear(); closed_ = true; return step; }
        if (hm_stage_ == HmStage::BodyReasoning) {
            hm_buf_.clear();
            in_reasoning_ = false;
            closed_       = true;
            hm_stage_     = HmStage::Header;
            return step;
        }
        if (hm_stage_ == HmStage::BodyContent) {
            hm_buf_.clear();
            hm_stage_ = HmStage::Header;
            return step;
        }
        if (hm_stage_ == HmStage::BodyCall) {
            hm_buf_.clear();
            step.content = std::string(markers::kHarmonyEnd);   // the parser needs the closer
            hm_stage_    = HmStage::Header;
            return step;
        }
    }
    hm_buf_.append(piece);
    for (;;) {
        switch (hm_stage_) {
            case HmStage::Header: {
                // [layout][start][role][ to=..<channel>]<channel><name>[ to=..]
                // [<constrain><type>]<message> — the content marker ends the header.
                ink_drop_lead(hm_buf_);   // the line breaks between blocks are layout
                if (hm_buf_.empty()) return step;
                const size_t ms = hm_buf_.find(markers::kHarmonyMessage);
                if (ms == std::string::npos) {
                    // No content marker yet. Hold only while a header may still be arriving
                    // (a marker begun or incomplete, or a channel name not yet spelled out);
                    // anything else is an answer with no framing at all, which stays content.
                    if (hm_may_open(hm_buf_)) return step;
                    hm_stage_ = HmStage::Plain;
                    continue;
                }
                const size_t ch      = hm_buf_.rfind(markers::kHarmonyChannel, ms);
                const size_t hdr_end = ms + markers::kHarmonyMessage.size();
                const size_t name_at
                    = (ch != std::string::npos && ch + markers::kHarmonyChannel.size() <= ms)
                          ? ch + markers::kHarmonyChannel.size()
                          : 0;
                const std::string      header(hm_buf_, 0, hdr_end);
                const std::string_view seg = std::string_view(header).substr(name_at, ms - name_at);
                hm_buf_.erase(0, hdr_end);
                undecided_ = false;
                // A recipient on the channel: ` to=functions.` makes it a call — in either
                // order upstream accepts (the recipient before or after the channel marker) —
                // and any other ` to=` is a recipient block, never a reasoning block.
                const bool is_call = header.find(markers::kHarmonyFunctions) != std::string::npos;
                const bool has_to  = header.find("to=") != std::string::npos;
                const bool analysis
                    = seg.size() >= markers::kHarmonyChannelAnalysis.size()
                      && seg.substr(0, markers::kHarmonyChannelAnalysis.size())
                             == markers::kHarmonyChannelAnalysis;
                if (is_call) {
                    // A call rides the channel: the header goes out with the block and the
                    // body keeps its closer, so the tool-call parser sees the block as the model wrote it.
                    step.content += header;
                    hm_stage_     = HmStage::BodyCall;
                    continue;
                }
                if (!has_to && analysis) {
                    in_reasoning_ = true;
                    hm_stage_     = HmStage::BodyReasoning;
                    continue;
                }
                // the `final` channel, a recipient-less commentary preamble, or anything
                // else with or without a recipient: content, framing stripped.
                in_reasoning_ = false;
                hm_stage_     = HmStage::BodyContent;
                continue;
            }
            case HmStage::BodyReasoning: {
                if (close_id_ >= 0) {   // the closer is a special token; text is not scanned
                    step.reasoning += hm_buf_;
                    hm_buf_.clear();
                    return step;
                }
                const size_t at = hm_buf_.find(markers::kHarmonyEnd);
                if (at != std::string::npos) {
                    step.reasoning += hm_buf_.substr(0, at);
                    hm_buf_.erase(0, at + markers::kHarmonyEnd.size());
                    in_reasoning_ = false;
                    closed_       = true;
                    hm_stage_     = HmStage::Header;
                    continue;
                }
                const size_t safe = hm_buf_.size() - text::partial_stop_suffix(hm_buf_, markers::kHarmonyEnd);
                step.reasoning   += hm_buf_.substr(0, safe);
                hm_buf_.erase(0, safe);
                return step;
            }
            case HmStage::BodyContent: {
                if (close_id_ >= 0) {
                    step.content += hm_buf_;
                    hm_buf_.clear();
                    return step;
                }
                const size_t at = hm_buf_.find(markers::kHarmonyEnd);
                if (at != std::string::npos) {
                    step.content += hm_buf_.substr(0, at);
                    hm_buf_.erase(0, at + markers::kHarmonyEnd.size());
                    hm_stage_ = HmStage::Header;
                    continue;
                }
                const size_t safe = hm_buf_.size() - text::partial_stop_suffix(hm_buf_, markers::kHarmonyEnd);
                step.content   += hm_buf_.substr(0, safe);
                hm_buf_.erase(0, safe);
                return step;
            }
            case HmStage::BodyCall: {
                if (close_id_ >= 0) {   // the closer is taken at the top; text is not scanned
                    step.content += hm_buf_;
                    hm_buf_.clear();
                    return step;
                }
                const size_t at = hm_buf_.find(markers::kHarmonyEnd);
                if (at != std::string::npos) {
                    step.content += hm_buf_.substr(0, at + markers::kHarmonyEnd.size());   // keep the closer
                    hm_buf_.erase(0, at + markers::kHarmonyEnd.size());
                    hm_stage_ = HmStage::Header;
                    continue;
                }
                const size_t safe = hm_buf_.size() - text::partial_stop_suffix(hm_buf_, markers::kHarmonyEnd);
                step.content   += hm_buf_.substr(0, safe);
                hm_buf_.erase(0, safe);
                return step;
            }
            case HmStage::Plain: {
                step.content += hm_buf_;
                hm_buf_.clear();
                return step;
            }
        }
    }
}

ReasoningStreamer::Step ReasoningStreamer::hm_flush() {
    Step step;
    switch (hm_stage_) {
        case HmStage::BodyReasoning: step.reasoning = hm_buf_; break;   // never closed: it stays reasoning
        case HmStage::Header:
            // A turn cut mid-header: a call that lost its content marker stays whole
            // for the parser; framing that never became a block is dropped.
            if (hm_buf_.find(markers::kHarmonyFunctions) != std::string::npos) step.content = hm_buf_;
            break;
        default: step.content = hm_buf_; break;   // BodyContent / BodyCall / Plain
    }
    hm_buf_.clear();
    return step;
}

namespace {
bool mg_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool mg_role_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
}
bool mg_recipient_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.' ||
           c == ':' || c == '/';
}

// Whether `buf` could still be the prefix of a Muse Glimmer block header:
//   [ws][<|start|><role>[ws]]to=<recipient>[ws][<|message|>]
// Returns false as soon as bytes rule out a header so plain unframed replies
// stream without waiting.
bool mg_may_open(std::string_view b) {
    if (b.size() > 256) return false;
    while (!b.empty() && mg_ws(b.front())) b.remove_prefix(1);
    if (b.empty()) return true;
    if (ink_prefix(b, markers::kMuseEom) || ink_starts(b, markers::kMuseEom) ||
        ink_prefix(b, markers::kMuseEot) || ink_starts(b, markers::kMuseEot))
        return true;
    if (ink_prefix(b, markers::kMuseStart)) return true;
    if (ink_starts(b, markers::kMuseStart)) {
        b.remove_prefix(markers::kMuseStart.size());
        size_t i = 0;
        while (i < b.size() && mg_role_char(b[i])) ++i;
        b.remove_prefix(i);
        while (!b.empty() && (b.front() == ' ' || b.front() == '\t')) b.remove_prefix(1);
        if (b.empty()) return true;
        if (ink_prefix(b, markers::kMuseMessage) || ink_starts(b, markers::kMuseMessage)) return true;
    }
    if (ink_prefix(b, markers::kMuseTo)) return true;
    if (ink_starts(b, markers::kMuseTo)) {
        b.remove_prefix(markers::kMuseTo.size());
        size_t i = 0;
        while (i < b.size() && mg_recipient_char(b[i])) ++i;
        b.remove_prefix(i);
        while (!b.empty() && (b.front() == ' ' || b.front() == '\t')) b.remove_prefix(1);
        if (b.empty()) return true;
        return ink_prefix(b, markers::kMuseMessage) || ink_starts(b, markers::kMuseMessage);
    }
    return false;
}

// Extract the recipient from a completed header before `<|message|>`.
// Returns empty string when no `to=<recipient>` is present.
std::string_view mg_extract_recipient(std::string_view header) {
    const size_t at = header.find(markers::kMuseTo);
    if (at == std::string_view::npos) return {};
    std::string_view r = header.substr(at + markers::kMuseTo.size());
    while (!r.empty() && mg_ws(r.back())) r.remove_suffix(1);
    return r;
}

// Find the earliest message or turn closer (`<|eom|>` or `<|eot|>`) in text mode.
std::pair<size_t, size_t> mg_find_closer(std::string_view s) {
    const size_t eom = s.find(markers::kMuseEom);
    const size_t eot = s.find(markers::kMuseEot);
    if (eom != std::string_view::npos && (eot == std::string_view::npos || eom <= eot))
        return {eom, markers::kMuseEom.size()};
    if (eot != std::string_view::npos)
        return {eot, markers::kMuseEot.size()};
    return {std::string_view::npos, 0};
}
}  // namespace

ReasoningStreamer::Step ReasoningStreamer::mg_push(std::string_view piece, int token_id) {
    Step step;
    if (close_id_ >= 0 && token_id == close_id_) {
        if (mg_stage_ == MgStage::Header) { mg_buf_.clear(); mg_after_block_ = true; return step; }
        if (mg_stage_ == MgStage::Plain) { mg_buf_.clear(); return step; }
        if (mg_stage_ == MgStage::BodyReasoning) {
            mg_buf_.clear();
            in_reasoning_   = false;
            closed_         = true;
            mg_stage_       = MgStage::Header;
            mg_after_block_ = true;
            return step;
        }
        if (mg_stage_ == MgStage::BodyContent) {
            mg_buf_.clear();
            mg_stage_       = MgStage::Header;
            mg_after_block_ = true;
            return step;
        }
    }
    mg_buf_.append(piece);
    for (;;) {
        switch (mg_stage_) {
            case MgStage::Header: {
                if (mg_after_block_) ink_drop_lead(mg_buf_);
                if (mg_buf_.empty()) return step;
                if (ink_starts(mg_buf_, markers::kMuseEom)) {
                    mg_buf_.erase(0, markers::kMuseEom.size());
                    mg_after_block_ = true;
                    continue;
                }
                if (ink_starts(mg_buf_, markers::kMuseEot)) {
                    mg_buf_.erase(0, markers::kMuseEot.size());
                    mg_after_block_ = true;
                    continue;
                }
                const size_t ms = mg_buf_.find(markers::kMuseMessage);
                if (ms == std::string::npos) {
                    if (mg_may_open(mg_buf_)) return step;
                    mg_stage_ = MgStage::Plain;
                    continue;
                }
                const std::string_view header(mg_buf_.data(), ms);
                if (!mg_may_open(header)) {
                    mg_stage_ = MgStage::Plain;
                    continue;
                }
                const std::string_view recipient = mg_extract_recipient(header);
                const bool             is_self   = recipient == "self";
                mg_buf_.erase(0, ms + markers::kMuseMessage.size());
                undecided_      = false;
                mg_after_block_ = false;
                if (is_self) {
                    in_reasoning_ = true;
                    mg_stage_     = MgStage::BodyReasoning;
                } else {
                    in_reasoning_ = false;
                    mg_stage_     = MgStage::BodyContent;
                }
                continue;
            }
            case MgStage::BodyReasoning: {
                if (close_id_ >= 0) {
                    step.reasoning += mg_buf_;
                    mg_buf_.clear();
                    return step;
                }
                const auto [at, len] = mg_find_closer(mg_buf_);
                if (at != std::string_view::npos) {
                    step.reasoning += mg_buf_.substr(0, at);
                    mg_buf_.erase(0, at + len);
                    in_reasoning_   = false;
                    closed_         = true;
                    mg_stage_       = MgStage::Header;
                    mg_after_block_ = true;
                    continue;
                }
                const size_t hold = std::max(text::partial_stop_suffix(mg_buf_, markers::kMuseEom),
                                             text::partial_stop_suffix(mg_buf_, markers::kMuseEot));
                const size_t safe = mg_buf_.size() - hold;
                step.reasoning   += mg_buf_.substr(0, safe);
                mg_buf_.erase(0, safe);
                return step;
            }
            case MgStage::BodyContent: {
                if (close_id_ >= 0) {
                    step.content += mg_buf_;
                    mg_buf_.clear();
                    return step;
                }
                const auto [at, len] = mg_find_closer(mg_buf_);
                if (at != std::string_view::npos) {
                    step.content += mg_buf_.substr(0, at);
                    mg_buf_.erase(0, at + len);
                    mg_stage_       = MgStage::Header;
                    mg_after_block_ = true;
                    continue;
                }
                const size_t hold = std::max(text::partial_stop_suffix(mg_buf_, markers::kMuseEom),
                                             text::partial_stop_suffix(mg_buf_, markers::kMuseEot));
                const size_t safe = mg_buf_.size() - hold;
                step.content     += mg_buf_.substr(0, safe);
                mg_buf_.erase(0, safe);
                return step;
            }
            case MgStage::Plain: {
                step.content += mg_buf_;
                mg_buf_.clear();
                return step;
            }
        }
    }
}

ReasoningStreamer::Step ReasoningStreamer::mg_flush() {
    Step step;
    switch (mg_stage_) {
        case MgStage::BodyReasoning: step.reasoning = mg_buf_; break;
        case MgStage::Header:
            if (!mg_after_block_) step.content = mg_buf_;
            break;
        default: step.content = mg_buf_; break;
    }
    mg_buf_.clear();
    return step;
}

ReasoningStreamer::Step ReasoningStreamer::flush() {
    if (dialect_.inkling()) return ink_flush();
    if (dialect_.harmony()) return hm_flush();
    if (dialect_.muse_glimmer()) return mg_flush();
    Step step;
    if (buffer_.empty()) return step;
    if (in_reasoning_) step.reasoning = buffer_;   // never closed: it stays reasoning
    // a lead still held after a closed block: its line breaks are layout
    else if (content_start_ || drop_newlines_) step.content = std::string(strip_leading_newlines(buffer_));
    else step.content = buffer_;
    buffer_.clear();
    return step;
}

}  // namespace lgc
