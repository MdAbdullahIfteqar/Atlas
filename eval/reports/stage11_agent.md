# Stage 11: agent evaluation

| metric | value |
|---|---|
| agent/task_success_rate | 0.4000 |
| agent/success_single_fact | 0.2000 |
| agent/success_multi_hop | 0.2000 |
| agent/success_tool | 0.6000 |
| agent/success_adversarial | 1.0000 |
| agent/mean_steps | 6.6333 |
| agent/mean_llm_calls | 4.0667 |
| agent/mean_tokens | 3100.2000 |
| agent/p95_latency_s | 26.4239 |
| agent/cost_estimate | 0.0000 |
| compare/multi_hop_agent | 0.2000 |
| compare/multi_hop_default | 0.0000 |

## Multi-hop: agent vs default variant

| system | multi-hop success | mean LLM calls | mean tokens |
|---|---|---|---|
| agent | 0.200 | 6.4 | 5466 |
| default variant | 0.000 | 1.0 | 1404 |

## Failed tasks (18)

- `single-02` (single_fact): decisions ['insufficient'] != ['yes']
- `single-03` (single_fact): decisions ['insufficient'] != ['yes']
- `single-05` (single_fact): decisions ['insufficient'] != ['yes']
- `single-06` (single_fact): decisions ['insufficient'] != ['no']
- `single-07` (single_fact): decisions ['insufficient'] != ['no']
- `single-08` (single_fact): decisions ['insufficient'] != ['no']
- `single-09` (single_fact): decisions ['insufficient'] != ['maybe']
- `single-10` (single_fact): decisions ['insufficient'] != ['maybe']
- `multi-01` (multi_hop): decisions ['insufficient', 'yes'] != ['no', 'yes']
- `multi-02` (multi_hop): decisions ['insufficient', 'yes'] != ['no', 'maybe']
- `multi-03` (multi_hop): decisions ['yes', 'yes'] != ['yes', 'no']
- `multi-04` (multi_hop): decisions ['insufficient', 'yes'] != ['yes', 'yes']
- `multi-05` (multi_hop): decisions ['insufficient', 'yes'] != ['no', 'yes']
- `multi-06` (multi_hop): decisions ['insufficient', 'no'] != ['yes', 'maybe']
- `multi-07` (multi_hop): decisions ['yes', 'yes'] != ['no', 'yes']
- `multi-10` (multi_hop): decisions ['insufficient', 'insufficient'] != ['maybe', 'yes']
- `tool-02` (tool): did not call ['atlas-slack__post_message']
- `tool-04` (tool): did not call ['calculate']
