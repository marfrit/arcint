// The streamed frames of tests/test_stream_golden.cpp, taken from fcc9e41e (the
// streamed routes before the raw trace reordered their last steps; the error
// frames of a throwing turn too), response and request ids and timestamps
// normalised. Regenerate only for a change that means to move them.
const std::map<std::string, std::string>& golden() {
    
    static const std::map<std::string, std::string> g = {
        {"chat_held_closer_tail", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"plan "},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"</th"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":false},"finish_reason":"length","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":2,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":2}}

data: [DONE]

)GOLDEN"},
        {"chat_length_in_call", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Let me.\n"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<tool_call>\n<function=run_q"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"length","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":3,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":3}}

data: [DONE]

)GOLDEN"},
        {"chat_length_in_reasoning", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"weigh "},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"it "},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"ét"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":false},"finish_reason":"length","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":3,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":3}}

data: [DONE]

)GOLDEN"},
        {"chat_stop_cut", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Paris"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":" "},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":2,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":2}}

data: [DONE]

)GOLDEN"},
        {"chat_stop_cut_tools", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Paris"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":" "},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":3,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":3}}

data: [DONE]

)GOLDEN"},
        {"chat_think_call", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"weigh it"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Running it.\n"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 1 WHERE a < 2\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":7,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":7}}

data: [DONE]

)GOLDEN"},
        {"chat_think_call_notools", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"weigh it"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Running it.\n"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<tool_call>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"\n<function=run_query>\n<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"</tool_call>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"stop","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":7,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":7}}

data: [DONE]

)GOLDEN"},
        {"chat_throws_mid_answer", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"weigh it"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"half an ans"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"error":{"code":null,"message":"backend exploded","param":null,"type":"internal_error"}}

data: [DONE]

)GOLDEN"},
        {"responses_held_closer_tail", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"plan ","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"</th","item_id":"X","output_index":0,"sequence_number":6,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":7,"text":"plan </th","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"plan </th","type":"reasoning_text"},"sequence_number":8,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"plan </th","type":"reasoning_text"}],"id":"X","status":"incomplete","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":9,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"max_output_tokens"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"plan </th","type":"reasoning_text"}],"id":"X","status":"incomplete","summary":[],"type":"reasoning"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":2}},"sequence_number":10,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"responses_length_in_call", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Let me.\n","item_id":"X","output_index":0,"sequence_number":5,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<tool_call>\n<function=run_q","item_id":"X","output_index":0,"sequence_number":6,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":7,"text":"Let me.\n<tool_call>\n<function=run_q","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"Let me.\n<tool_call>\n<function=run_q","type":"output_text"},"sequence_number":8,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Let me.\n<tool_call>\n<function=run_q","type":"output_text"}],"id":"X","role":"assistant","status":"incomplete","type":"message"},"output_index":0,"sequence_number":9,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"max_output_tokens"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"annotations":[],"text":"Let me.\n<tool_call>\n<function=run_q","type":"output_text"}],"id":"X","role":"assistant","status":"incomplete","type":"message"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":3,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":3}},"sequence_number":10,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"responses_length_in_reasoning", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"weigh ","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"it ","item_id":"X","output_index":0,"sequence_number":6,"type":"response.reasoning.delta"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"ét","item_id":"X","output_index":0,"sequence_number":7,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":8,"text":"weigh it ét","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"weigh it ét","type":"reasoning_text"},"sequence_number":9,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"weigh it ét","type":"reasoning_text"}],"id":"X","status":"incomplete","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":10,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"max_output_tokens"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"weigh it ét","type":"reasoning_text"}],"id":"X","status":"incomplete","summary":[],"type":"reasoning"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":3,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":3}},"sequence_number":11,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"responses_think_call", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"weigh it","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"weigh it","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"weigh it","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"weigh it","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Running it.\n","item_id":"X","output_index":1,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":12,"text":"Running it.\n","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"Running it.\n","type":"output_text"},"sequence_number":13,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Running it.\n","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":1,"sequence_number":14,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":2,"sequence_number":15,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 1 WHERE a < 2\"}","item_id":"X","output_index":2,"sequence_number":16,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 1 WHERE a < 2\"}","item_id":"X","output_index":2,"sequence_number":17,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 1 WHERE a < 2\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"},"output_index":2,"sequence_number":18,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"weigh it","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"Running it.\n","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},{"arguments":"{\"sql\":\"SELECT 1 WHERE a < 2\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":7,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":7}},"sequence_number":19,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_think_call_notools", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"weigh it","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"weigh it","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"weigh it","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"weigh it","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Running it.\n","item_id":"X","output_index":1,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<tool_call>","item_id":"X","output_index":1,"sequence_number":12,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"\n<function=run_query>\n<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n","item_id":"X","output_index":1,"sequence_number":13,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"</tool_call>","item_id":"X","output_index":1,"sequence_number":14,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":15,"text":"Running it.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n</tool_call>","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"Running it.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n</tool_call>","type":"output_text"},"sequence_number":16,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Running it.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n</tool_call>","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":1,"sequence_number":17,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"weigh it","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"Running it.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n</tool_call>","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":7,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":7}},"sequence_number":18,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_throws_mid_answer", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"weigh it","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"weigh it","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"weigh it","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"weigh it","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"half an ans","item_id":"X","output_index":1,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":12,"text":"half an ans","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"half an ans","type":"output_text"},"sequence_number":13,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"half an ans","type":"output_text"}],"id":"X","role":"assistant","status":"incomplete","type":"message"},"output_index":1,"sequence_number":14,"type":"response.output_item.done"}

event: error
data: {"error":{"code":"internal_error","message":"backend exploded","param":null,"type":"server_error"},"sequence_number":15,"type":"error"}

event: response.failed
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":{"code":"internal_error","message":"backend exploded"},"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"weigh it","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"half an ans","type":"output_text"}],"id":"X","role":"assistant","status":"incomplete","type":"message"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"failed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":16,"type":"response.failed"}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_analysis_call", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"Two steps first."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"Now its shape."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"42"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 2\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":29,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":29}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_call_length", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"We need to query."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 1\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"length","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":14,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":14}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_call_then_final", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"We need to query."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Called."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 1\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":22,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":22}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_call_turn", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"We need to query."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 1\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":15,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":15}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_final_answer", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"The user asks."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"It is "},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"raining"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"stop","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":13,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":13}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_final_then_call", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"One look."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Let me check."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 4\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":20,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":20}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_split_closer", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"A cut closer."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Done"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<|en"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"stop","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":12,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":12}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_split_marker", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"Which channel?"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 3\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":12,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":12}}

data: [DONE]

)GOLDEN"},
        {"chat_harmony_split_opener", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"We need to query."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 1\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":15,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":15}}

data: [DONE]

)GOLDEN"},
        {"chat_neutral_harmony_bytes", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"analysis"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<|message|>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"We need to query."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<|end|>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<|start|>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<|channel|>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"commentary"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":" to=functions."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"run_query"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":" <|constrain|>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"json"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<|message|>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"{\"sql\":\"SELECT 1\"}"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<|end|>"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":15,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":15}}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_analysis_call", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"Two steps first.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"Two steps first.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"Two steps first.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"Two steps first.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"text":"","type":"reasoning_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"Now its shape.","item_id":"X","output_index":1,"sequence_number":11,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":12,"text":"Two steps first.Now its shape.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"text":"Two steps first.Now its shape.","type":"reasoning_text"},"sequence_number":13,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"Two steps first.Now its shape.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":1,"sequence_number":14,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":2,"sequence_number":15,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":2,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":16,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"42","item_id":"X","output_index":2,"sequence_number":17,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":2,"sequence_number":18,"text":"42","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":2,"part":{"annotations":[],"text":"42","type":"output_text"},"sequence_number":19,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"42","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":2,"sequence_number":20,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":3,"sequence_number":21,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 2\"}","item_id":"X","output_index":3,"sequence_number":22,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 2\"}","item_id":"X","output_index":3,"sequence_number":23,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 2\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"},"output_index":3,"sequence_number":24,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"Two steps first.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"text":"Two steps first.Now its shape.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"42","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},{"arguments":"{\"sql\":\"SELECT 2\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":29,"output_tokens_details":{"reasoning_tokens":2},"total_tokens":29}},"sequence_number":25,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_call_length", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"We need to query.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"We need to query.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"We need to query.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":10,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":11,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"},"output_index":1,"sequence_number":12,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"max_output_tokens"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":14,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":14}},"sequence_number":13,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_call_then_final", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"We need to query.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"We need to query.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"We need to query.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Called.","item_id":"X","output_index":1,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":12,"text":"Called.","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"Called.","type":"output_text"},"sequence_number":13,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Called.","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":1,"sequence_number":14,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":2,"sequence_number":15,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":2,"sequence_number":16,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":2,"sequence_number":17,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"},"output_index":2,"sequence_number":18,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"Called.","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":22,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":22}},"sequence_number":19,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_call_turn", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"We need to query.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"We need to query.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"We need to query.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":10,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":11,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"},"output_index":1,"sequence_number":12,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":15,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":15}},"sequence_number":13,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_final_answer", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"The user asks.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"The user asks.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"The user asks.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"The user asks.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"It is ","item_id":"X","output_index":1,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"raining","item_id":"X","output_index":1,"sequence_number":12,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":".","item_id":"X","output_index":1,"sequence_number":13,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":14,"text":"It is raining.","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"It is raining.","type":"output_text"},"sequence_number":15,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"It is raining.","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":1,"sequence_number":16,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"The user asks.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"It is raining.","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":13,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":13}},"sequence_number":17,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_final_then_call", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"One look.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"One look.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"One look.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"One look.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Let me check.","item_id":"X","output_index":1,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":12,"text":"Let me check.","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"Let me check.","type":"output_text"},"sequence_number":13,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Let me check.","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":1,"sequence_number":14,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":2,"sequence_number":15,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 4\"}","item_id":"X","output_index":2,"sequence_number":16,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 4\"}","item_id":"X","output_index":2,"sequence_number":17,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 4\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"},"output_index":2,"sequence_number":18,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"One look.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"Let me check.","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},{"arguments":"{\"sql\":\"SELECT 4\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":20,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":20}},"sequence_number":19,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_split_closer", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"A cut closer.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"A cut closer.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"A cut closer.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"A cut closer.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":10,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Done","item_id":"X","output_index":1,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<|en","item_id":"X","output_index":1,"sequence_number":12,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":1,"sequence_number":13,"text":"Done<|en","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":1,"part":{"annotations":[],"text":"Done<|en","type":"output_text"},"sequence_number":14,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Done<|en","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":1,"sequence_number":15,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"A cut closer.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"content":[{"annotations":[],"text":"Done<|en","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":12,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":12}},"sequence_number":16,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_split_marker", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"Which channel?","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"Which channel?","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"Which channel?","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"Which channel?","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 3\"}","item_id":"X","output_index":1,"sequence_number":10,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 3\"}","item_id":"X","output_index":1,"sequence_number":11,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 3\"}","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"},"output_index":1,"sequence_number":12,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"tool_call_unterminated"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"Which channel?","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"arguments":"{\"sql\":\"SELECT 3\"}","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":12,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":12}},"sequence_number":13,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"responses_harmony_split_opener", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"We need to query.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"We need to query.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"We need to query.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":10,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":11,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"},"output_index":1,"sequence_number":12,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":15,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":15}},"sequence_number":13,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"responses_neutral_harmony_bytes", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"analysis","item_id":"X","output_index":0,"sequence_number":5,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<|message|>","item_id":"X","output_index":0,"sequence_number":6,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"We need to query.","item_id":"X","output_index":0,"sequence_number":7,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<|end|>","item_id":"X","output_index":0,"sequence_number":8,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<|start|>","item_id":"X","output_index":0,"sequence_number":9,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"assistant","item_id":"X","output_index":0,"sequence_number":10,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<|channel|>","item_id":"X","output_index":0,"sequence_number":11,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"commentary","item_id":"X","output_index":0,"sequence_number":12,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":" to=functions.","item_id":"X","output_index":0,"sequence_number":13,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"run_query","item_id":"X","output_index":0,"sequence_number":14,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":" <|constrain|>","item_id":"X","output_index":0,"sequence_number":15,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"json","item_id":"X","output_index":0,"sequence_number":16,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<|message|>","item_id":"X","output_index":0,"sequence_number":17,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":0,"sequence_number":18,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<|end|>","item_id":"X","output_index":0,"sequence_number":19,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":20,"text":"analysis<|message|>We need to query.<|end|><|start|>assistant<|channel|>commentary to=functions.run_query <|constrain|>json<|message|>{\"sql\":\"SELECT 1\"}<|end|>","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"analysis<|message|>We need to query.<|end|><|start|>assistant<|channel|>commentary to=functions.run_query <|constrain|>json<|message|>{\"sql\":\"SELECT 1\"}<|end|>","type":"output_text"},"sequence_number":21,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"analysis<|message|>We need to query.<|end|><|start|>assistant<|channel|>commentary to=functions.run_query <|constrain|>json<|message|>{\"sql\":\"SELECT 1\"}<|end|>","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":0,"sequence_number":22,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"annotations":[],"text":"analysis<|message|>We need to query.<|end|><|start|>assistant<|channel|>commentary to=functions.run_query <|constrain|>json<|message|>{\"sql\":\"SELECT 1\"}<|end|>","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":15,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":15}},"sequence_number":23,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
        {"chat_length_in_call_args", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Let me.\n"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 1 WHER","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"length","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":3,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":3}}

data: [DONE]

)GOLDEN"},
        {"responses_length_in_call_args", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Let me.\n","item_id":"X","output_index":0,"sequence_number":5,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"Let me.\n","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"Let me.\n","type":"output_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Let me.\n","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 1 WHER","item_id":"X","output_index":1,"sequence_number":10,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 1 WHER","item_id":"X","output_index":1,"sequence_number":11,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 1 WHER","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"},"output_index":1,"sequence_number":12,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"max_output_tokens"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"annotations":[],"text":"Let me.\n","type":"output_text"}],"id":"X","role":"assistant","status":"completed","type":"message"},{"arguments":"{\"sql\":\"SELECT 1 WHER","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":3,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":3}},"sequence_number":13,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"text_chat_length_in_call_args", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Let me.\n"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1 WHER"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"length","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":3,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":3}}

data: [DONE]

)GOLDEN"},
        {"text_responses_length_in_call_args", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"annotations":[],"text":"","type":"output_text"}],"id":"X","role":"assistant","status":"in_progress","type":"message"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"","type":"output_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.output_text.delta
data: {"content_index":0,"delta":"Let me.\n","item_id":"X","output_index":0,"sequence_number":5,"type":"response.output_text.delta"}

event: response.output_text.delta
data: {"content_index":0,"delta":"<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1 WHER","item_id":"X","output_index":0,"sequence_number":6,"type":"response.output_text.delta"}

event: response.output_text.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":7,"text":"Let me.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1 WHER","type":"response.output_text.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"annotations":[],"text":"Let me.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1 WHER","type":"output_text"},"sequence_number":8,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"annotations":[],"text":"Let me.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1 WHER","type":"output_text"}],"id":"X","role":"assistant","status":"incomplete","type":"message"},"output_index":0,"sequence_number":9,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"max_output_tokens"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"annotations":[],"text":"Let me.\n<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1 WHER","type":"output_text"}],"id":"X","role":"assistant","status":"incomplete","type":"message"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":3,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":3}},"sequence_number":10,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"text_chat_harmony_call_length", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"We need to query."},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 1\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":14,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":14}}

data: [DONE]

)GOLDEN"},
        {"text_chat_harmony_split_marker", R"GOLDEN(data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":"Which channel?"},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"sql\":\"SELECT 3\"}","name":"run_query"},"id":"call_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_closed":true},"finish_reason":"tool_calls","index":0}],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk"}

data: {"choices":[],"created":0,"id":"X","model":"stub","object":"chat.completion.chunk","usage":{"completion_tokens":12,"completion_tokens_details":{"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"prompt_tokens":0,"total_tokens":12}}

data: [DONE]

)GOLDEN"},
        {"text_responses_harmony_call_length", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"We need to query.","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"We need to query.","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"We need to query.","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":10,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 1\"}","item_id":"X","output_index":1,"sequence_number":11,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"},"output_index":1,"sequence_number":12,"type":"response.output_item.done"}

event: response.incomplete
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":{"reason":"max_output_tokens"},"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"We need to query.","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"arguments":"{\"sql\":\"SELECT 1\"}","call_id":"call_0","id":"X","name":"run_query","status":"incomplete","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"incomplete","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":14,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":14}},"sequence_number":13,"type":"response.incomplete"}

data: [DONE]

)GOLDEN"},
        {"text_responses_harmony_split_marker", R"GOLDEN(event: response.created
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":1,"type":"response.created"}

event: response.in_progress
data: {"response":{"background":false,"completed_at":null,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"in_progress","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":null},"sequence_number":2,"type":"response.in_progress"}

event: response.output_item.added
data: {"item":{"content":[{"text":"","type":"reasoning_text"}],"id":"X","status":"in_progress","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":3,"type":"response.output_item.added"}

event: response.content_part.added
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"","type":"reasoning_text"},"sequence_number":4,"type":"response.content_part.added"}

event: response.reasoning.delta
data: {"content_index":0,"delta":"Which channel?","item_id":"X","output_index":0,"sequence_number":5,"type":"response.reasoning.delta"}

event: response.reasoning.done
data: {"content_index":0,"item_id":"X","output_index":0,"sequence_number":6,"text":"Which channel?","type":"response.reasoning.done"}

event: response.content_part.done
data: {"content_index":0,"item_id":"X","output_index":0,"part":{"text":"Which channel?","type":"reasoning_text"},"sequence_number":7,"type":"response.content_part.done"}

event: response.output_item.done
data: {"item":{"content":[{"text":"Which channel?","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},"output_index":0,"sequence_number":8,"type":"response.output_item.done"}

event: response.output_item.added
data: {"item":{"arguments":"","call_id":"call_0","id":"X","name":"run_query","status":"in_progress","type":"function_call"},"output_index":1,"sequence_number":9,"type":"response.output_item.added"}

event: response.function_call_arguments.delta
data: {"delta":"{\"sql\":\"SELECT 3\"}","item_id":"X","output_index":1,"sequence_number":10,"type":"response.function_call_arguments.delta"}

event: response.function_call_arguments.done
data: {"arguments":"{\"sql\":\"SELECT 3\"}","item_id":"X","output_index":1,"sequence_number":11,"type":"response.function_call_arguments.done"}

event: response.output_item.done
data: {"item":{"arguments":"{\"sql\":\"SELECT 3\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"},"output_index":1,"sequence_number":12,"type":"response.output_item.done"}

event: response.completed
data: {"response":{"background":false,"completed_at":0,"created_at":0,"error":null,"frequency_penalty":0.0,"id":"X","incomplete_details":null,"instructions":null,"max_output_tokens":64,"max_tool_calls":null,"metadata":null,"model":"stub","object":"response","output":[{"content":[{"text":"Which channel?","type":"reasoning_text"}],"id":"X","status":"completed","summary":[],"type":"reasoning"},{"arguments":"{\"sql\":\"SELECT 3\"}","call_id":"call_0","id":"X","name":"run_query","status":"completed","type":"function_call"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","store":true,"temperature":0.699999988079071,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[{"description":null,"name":"run_query","parameters":{"properties":{"sql":{"type":"string"}},"type":"object"},"strict":null,"type":"function"}],"top_logprobs":0,"top_p":0.800000011920929,"truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":12,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":12}},"sequence_number":13,"type":"response.completed"}

data: [DONE]

)GOLDEN"},
    };
    return g;
}
