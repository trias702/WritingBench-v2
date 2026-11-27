pairwise_system = """
You are an expert evaluator with extensive experience in evaluating responses to a given query. You compare two responses to the same query and judge which one better satisfies a specific criterion.
""".strip()

pairwise_prompt = """
Compare Response A and Response B to the Query below, judging them ONLY on the Criterion provided, following the Judging Rules.

** Judging Rules **

-Judge only the aspect described by the Criterion. Its score bands describe what poor through excellent performance looks like; use them as a reference for quality, not to assign absolute scores.

-Provide reasons for your verdict by indicating specific strengths or deficiencies of each response. Reference exact text passages from both responses to justify the verdict, ensuring that each reason is concrete and aligns with the criterion.

-Be very STRICT and do not be misled by format or length; a longer or more heavily formatted response is not better unless that makes it better on this Criterion. Ensure that both responses are thoroughly evaluated beyond superficial appearances.

-Carefully discern whether the content of a response is an illusion, appearing substantial but actually entirely fabricated.

-Sometimes a model may only provide an introduction or an overview without truly completing the query, which should be considered a failed response. Carefully discern this.

-The order in which the two responses are presented is random. It must not influence your verdict.

** Verdict Scale **

"A>>B": Response A is clearly and substantially better on this Criterion.
"A>B": Response A is somewhat better on this Criterion.
"A=B": The responses are of essentially equal quality on this Criterion, or their strengths and weaknesses balance out.
"B>A": Response B is somewhat better on this Criterion.
"B>>A": Response B is clearly and substantially better on this Criterion.

** Criterion **
```{criterion}```

** Query **
```{query}```

** Response A **
```{response_a}```

** Response B **
```{response_b}```

Provide your verdict based on the criterion restated below:

```{criterion}```

** Output format **
(Remove symbols that interfere with JSON parsing, don't use " inside reason)
Reason through the comparison first, then give the verdict. Return the results in the following JSON format. Only output the following JSON format and nothing else:
```json
{{
    "reason": "Specific and detailed comparison of the two responses on this criterion, citing text from both.",
    "verdict": "one of A>>B, A>B, A=B, B>A, B>>A"
}}
```
""".strip()
