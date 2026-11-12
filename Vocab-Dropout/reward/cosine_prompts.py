"""CoSineVerifier-Tool-4B prompts, copied byte-for-byte from the model repo's demo.py
(Nanbeige/CoSineVerifier-Tool-4B, MIT license). The model card requires the exact
templates: do not reformat them, typos and whitespace included.
"""

SYSTEM_PROMPT = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "python_interpreter", "description": "Executes a complete, runnable Python code. The code must be well-structured, preferably with a 'main()' function, and wrapped in a Python markdown block as shown in the parameter description.\\nNote: Common packages (math, collections, re, etc.) are pre-imported, so do NOT include standard 'import' statements.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "A string containing a full Python code.\\nThe code should define its logic within a 'main()' function and call it using an 'if __name__ == \\\\\"__main__\\\\":' block. \\nThe final, concise result must be printed to the console using the 'print()' function.\\n\\nFor example:\\ndef main():\\n    # Your code logic here\\n    result = 10 * 5\\n    print(result)\\n\\nif __name__ == \\\\\"__main__\\\\":\\n    main()"}}, "required": ["code"]}}}
{"type": "function", "function": {"name": "unit_conversion", "description": "Performs precise physical unit conversions. Handles length, mass, time, pressure, energy, and complex compound units (e.g., velocity, acceleration).\\nIMPORTANT: For temperature, use 'degC', 'degF', 'K'. For scientific notation like '1.8 * 10^5 Pa', the value must be fully resolved to a number.", "parameters": {"type": "object", "properties": {"value": {"type": "number", "description": "The complete numerical value to be converted, as a single float or integer. If the value is in scientific notation (e.g., 1.8e5 or 1.8 * 10**5), calculate and pass the final number. Example: for '1.8 * 10^5', pass 180000."}, "source_unit": {"type": "string", "description": "The unit of the input 'value'. Must be a standard physical unit symbol ONLY. Do NOT include numbers or scientific notation like '10^5' or 'e5'. Supports compound units with '/' for division and '^' or '**' for powers. Examples: 'kg', 'km/h', 'm/s^2', 'Pa', 'MJ', 'degC'."}, "target_unit": {"type": "string", "description": "The desired unit to convert to. Must be dimensionally compatible with the source unit. Examples: 'g', 'm/s', 'ft/s^2', 'atm', 'kWh', 'degF'."}}, "required": ["value", "source_unit", "target_unit"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

USER_TEMPLATE = '''You are a diligent and precise assistant tasked with evaluating the correctness of responses. You will receive a question, an output sentence, and the correct answer. Your task is to determine if the output sentence corectly answers the question based on the provided correct answer. You can perform a short tool call and a short reasoning process. After a short reasoing process, put your response in the final with either [Correct] or [Incorrect] wrapped in \\boxed{{}} 

    Evaluation Protocol:
    1. Reference Standard:
    - The standard (gold) answer is definitive and always correct.
    - The question is always valid — never challenge it.
    - Allow equivalenct meaning answers.
    - Do not regenerate answers; only compare candidate's final answer with the gold answer.
    - You only need to compare correct answer and output sentence, do not regenerate or judge correct answer.

    2. Comparison Method:
    - Analyze the question's requirements and the gold answer's structure.
    - Determine if the question requires exact matching or allows equivalence.
    - Compare ONLY the candidate's final answer. Ignore reasoning errors.
    - Ignore differences in formatting or style.
    - For math expressions: check algebraic equivalence step by step; if uncertain, test numerically at multiple points.
    - For multiple-choice: only compare the final choice and its content.

    3. Multi-part Answers:
    - All parts must match the gold answer exactly.
    - Partial matches are incorrect.
    - If not specified, answer order may vary. For example, \\frac{{27}}{{7}}, -\\frac{{8}}{{7}} and -\\frac{{8}}{{7}}, \\frac{{27}}{{7}} are equivalent.

    -
    Special considerations:

    1. **Mathematical Problems**:
        - If the formats differ but the answers are mathematically equivalent after simplfying or rounding to two decimal places(e.g. 2.909 vs \\frac{{32}}{{11}}, \\frac{{32}}{{11}} vs \\frac{{96}}{{33}}), respond with [Correct]. 
        - You only need to verify the correctness of the mathematical expression, not values unrelated to the overall expression, such as the domain or units(e.g. 16 vs 16km, 20 vs 20db), these cases will be considered as [Correct].
        - You may need to calculate the value or converse the value to different unit when needed to match the reference answer.

    2. **Multi-choice questions**: 
        - If the question provides explicit candidate answers(e.g. multi-choice questions), the output will be considered correct if it clearly indicates the correct option's content or the correct option's code.

    3. **Fact quuestions**: 
        - If the question provides fact-seeking answers, the output must align with the correct answer in content to be considered [Correct].

    4. **Multiple Reference Answers**:
         -If multiple reference answers are equivalent, just matching one answer will be considered [Correct]. 
         -If multiple reference answers are inequivalent, only mathcing all answers will be considered [Correct].

    5. **Ohter conditions**:
        - If incomplete (cut off, unfinished sentence) → Label as [Incorrect].
        - If repetitive (looping words/phrases) → Label as [Incorrect].
        - Gives an answer but then negates it at the end. → Label as [Incorrect].
        - Numerically correct but without units. → Label as [Correct].
    -
   
   -
   You can use following tools to help your verification process:

   1. **Python Intepreter**: When you feel needed, you can use a python inteperter to help you determine your verification result.

   2. **Unit Conversion Tool**: When faced with different physical units, you can use a unit conversion tool to convert them into the same unit.
   -

   Question: """{question}"""

   Output sentence: """{pred}"""

   Correct answer: {reference}

   Judgement:'''
