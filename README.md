# 大模型线上推理与 SGLang 生产工程学习索引

> 目标：从真实流量、监控异动和生产故障倒推推理引擎内部机制，积累可迁移的排障直觉、容量规划能力与技术判断力。
>
> 初版：2026-12-12。仅收录公开资料。不做教材正文、部署命令合集或论文排行榜。每个专题独立开 Chat，输入完整原文，逐课学习。

## 使用方式

- 首读：优先具有一手工程证据、可追溯实验或直接适用的源码材料。
- 实战：区分真实生产、实验室测试和厂商交付实验。作者有工程经验不代表每项结论通用。
- 论文：读问题、假设、瓶颈实测和实验边界，不代表生产已部署。
- 源码/手册：对照实际 SGLang 版本、内部 fork 和硬件，必要时固定 commit。
- Issue/PR/路线图：区分用户报告、已确认根因、未合并变更和已修复问题。
- 标注「新增」为本轮主动扩充资源。母篇和短子篇、事故双视角、转载不算独立证据。
- 不把原始请求、内部日志、代码或截图写入公开仓库；若文章不可访问，不凭标题补全。

## 0. 建议首读顺序

1. AWS 中国 SGLang 实战（第 2 章）：先建立压测、部署选型和三层监控的整体直觉。
2. BBuf 工程技能库 + SGLang 调参文档（第 1 章）：从启动日志、队列、内存和 trace 学习分诊。
3. AgentX 完整母篇（第 2 章）：理解真实多轮 Agent 流量、缓存、突发、吞吐与体感。短子篇不用重复精读。
4. 赵晨阳源码走读 + Production Metrics（第 1 章）：把外部指标和内部请求生命周期对上号。
5. 蚂蚁 H20 生产实践 + Luchang Li 配比论文（第 4 章）：结合阶段容量与延迟目标进行 P/D 算账。
6. Cloudflare 事故 + SGLang 上游修复（第 5 章）：请求拒绝、取消、缓存所有权与跨机传输正确性。
7. GLM-5.3 稀疏注意力 + HiSparse + Unified Memory（第 3 章）：从模型结构理解显存容量、带宽和状态池生命周期。
8. Modal Coding Agent 实战 + Anyscale 自建 GLM（第 2 章）：换部署方交叉验证经验，避免过拟合某一模型或引擎。

### 五层认知地图

| 层级 | 核心词汇 | 应建立的工程判断 |
| --- | --- | --- |
| 流量、网关、体感 | Input/Output Sequence Length（ISL/OSL，输入/输出长度）、Effective ISL（扣除可复用前缀后的有效输入长度）、Time to First Token（TTFT，首 Token 延迟）、Time per Output Token（TPOT，每输出 Token 平均耗时）、Inter-Token Latency（ITL，逐 Token 间隔）、Service Level Objective（SLO，服务目标）、Goodput（达标有效吞吐）、Cache-aware Routing、准入、负载均衡 | 为什么吞吐不变但尾延迟上升？为什么高命中路由会导致热点？ |
| 部署与并行 | Prefill/Decode（P/D，预填充/解码）、Colocation（混部）、Disaggregation（分离）、Tensor/Data/Pipeline/Context/Expert Parallelism（TP/DP/PP/CP/EP，张量/数据/流水线/上下文/专家并行）、Data Parallel Attention（DPA）、Remote Direct Memory Access（RDMA，远程直接内存访问）、NVLink、Mooncake、NIXL | 何时分离，副本和卡怎么配，网络如何限制收益？ |
| 调度与执行 | Continuous Batching（连续批处理）、Waiting Queue、Running Batch、Chunked Prefill（分块预填充）、Retract/Preemption（撤回/抢占）、Overlap Scheduler、CUDA Graph、Speculative Decoding（投机解码） | 为什么队列不空而 GPU 空闲？为何单步慢？重算如何影响尾延迟？ |
| 模型与内存 | Full Attention、Sliding Window Attention（SWA，滑窗）、Multi-head Latent Attention（MLA，潜在注意力）、DeepSeek Sparse Attention（DSA）、Indexer、Kimi Delta Attention（KDA）、Gated DeltaNet、Key-Value Cache（KV Cache，键值缓存）、RadixCache、HiCache、HiSparse、Unified Memory、High Bandwidth Memory（HBM，高带宽显存）/DRAM（主机内存） | 状态的单位、增长曲线、可共享性、恢复性与生命周期是什么？ |
| 可观测性与可靠性 | Prometheus、Grafana、Histogram/Counter/Gauge、ForwardPass Metric（FPM）、各阶段队列、传输、请求 trace、GPU/网络、Watchdog、取消、健康检查、重放 | 指标来自哪里，是否只是结果？如何用证据排除竞争解释？ |

初版正式目录：96 条分章节资源（含同源短文/备用入口），其中 31 条为主动扩充；附录作者入口不重复计数。

---

## 1. SGLang 调度、监控与排障

**目标：** 把 API、Tokenizer、Scheduler、Model Runner、缓存分配、流式响应及外部指标串起来。

- [BBuf/AI-Infra-Auto-Driven-SKILLS](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS) — **首读·工程技能库**。重点读 sglang-prod-incident-triage、llm-serving-capacity-planner、llm-torch-profiler-analysis、llm-serving-auto-benchmark；从日志、显存账本、性能 trace 和历史 PR 学习可复用的排障步骤。
- [Agent-Assisted SGLang Development: An Initial Exploration](https://www.lmsys.org/blog/2026-07-02-agent-assisted-sglang-development/) — **2026-07·维护者**。如何把复现、CUDA 崩溃排查、性能分析、实验验收沉淀为可执行流程；沿原文技能链接阅读。 附：[主仓 CI Workflow Orchestration Guide](https://github.com/sgl-project/sglang/blob/main/.agents/skills/ci-workflow-guide/SKILL.md)，主要讲 CI 分层、测试调度与故障定位，并不是线上 Serving 分诊手册。
- [赵晨阳：SGLang 源码走读](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/code-walk-through/readme.md) — **首读·中文系列**。调度、运行时、并行与真实实现；先确认文章所用版本。
- [SGLang Hyperparameter Tuning](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning) — **首读·官方**。token usage、queue length、schedule-conservativeness、mem-fraction-static。注意文档中的队列和高水位建议主要针对满载离线吞吐。 另附：[旧版文档 Markdown 源文件](https://github.com/sgl-project/sgl-project.github.io/blob/main/_sources/advanced_features/hyperparameter_tuning.md)（该仓库已于 2026-06-16 归档，只用于历史对照，优先当前文档）。
- [SGLang Prometheus Metrics: A Guide for Production Monitoring](https://kuncoro.io/blog/sglang-prometheus-metrics-guide/) — **2026-01·第三方教程**。监控指标、PromQL、告警示例；命名、标签和阈值要与真实版本对照，不照抄。
- [Production Metrics](https://docs.sglang.io/docs/references/production_metrics) — **官方字典**。指标定义、输出样例、Grafana 接入。
- [metrics_collector.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py) — **新增·源码**。追指标类型、标签、采集和更新位置；按版本固定代码。
- [scheduler.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) — **新增·源码**。waiting/running、分离队列、释放与空闲判断；从指标追到状态机。
- [SGLang 官方监控示例](https://github.com/sgl-project/sglang/blob/main/examples/monitoring/README.md) — **新增·官方**。Prometheus/Grafana 配置和仪表盘。
- [sgl-router monitoring](https://github.com/sgl-project/sglang/blob/main/sgl-router/monitoring/README.md) — **新增·官方**。区分网关入口、已派发请求、返回状态、错误。
- [Observability](https://docs.sglang.io/docs/advanced_features/observability) — **官方**。请求转储、回放、在线日志配置；勿公开真实请求。
- [Environment Variables](https://docs.sglang.io/docs/references/environment_variables) — **官方**。超时、通信、调试开关、默认值与版本。
- [DP, DPA and SGLang DP Router](https://docs.sglang.io/docs/advanced_features/dp_dpa_smg_guide) — **官方**。分清数据并行、注意力数据并行与网关。
- [llm-d Model Server Metrics](https://llm-d.ai/docs/operations/observability/model-server-metrics) — **官方字典**。对照 SGLang、HiCache 与其他引擎。
- [NVIDIA AIPerf Server Metrics Collection](https://docs.nvidia.com/aiperf/server-metrics/server-metrics-collection) — **官方字典**。结合客户端压测和服务端采样，避免混淆两端延迟。
- [SGLang PR #10804: Fine-Grained Tracking for Request Latency](https://github.com/sgl-project/sglang/pull/10804) — **新增·已合并 PR**。理解请求级阶段打点以及可能重叠的耗时。
- [SovietPower：SGLang 源码笔记](https://www.cnblogs.com/SovietPower/p/20334169) — **新增·2026-06·中文**。分离请求阶段、trace 和具体计时范围。
- [Reliable LLM Inference at Scale](https://www.databricks.com/blog/reliable-llm-inference-scale) — **新增·2026-05·首读·生产**。Databricks 多租户容量、负载感知路由、黑盒健康检查、自动恢复；区分可靠性和性能。
- [Boosting multimodal inference performance by >10% with a single Python dictionary](https://modal.com/blog/boosting-multimodal-inference-performance-by-greater-than-10-with-a-single-python-dictionary) — **新增·2026-05·实战**。Modal 使用 CPU 火焰图定位调度热点；GPU 利用率不高时也要检查 Python/CPU。
- [Announcing SGLang v1.0](https://www.lmsys.org/blog/2026-12-04-sglang-v1/) — **2026-12-04·发布**。兼容性与升级背景，不能假定内部 fork 已具备新特性。
- [Development Roadmap 2026 Q4 #42473](https://github.com/sgl-project/sglang/issues/42473) — **路线图**。了解未来开发方向；未完成事项不等于已发布功能。

**伴读问题：** 一个排队请求是否持有缓存？KV pool 使用率是否等同于物理显存占用？如何从具体队列确定后续应查 CPU、GPU、传输还是网关？Histogram 的 P99 如何聚合？

---

## 2. 真实负载、Goodput、压测与路由

**目标：** 结合输入输出分布、会话依赖、缓存命中、突发负载与服务目标进行容量规划。

- [AWS 中国：基于 SGLang 的大模型推理实践——从 benchmark 方法论到部署方案选型与调优](https://aws.amazon.com/cn/blogs/china/based-on-sglang-large-model-inference-practice/) — **首读·2026-07-21·交付实战**。先读测试规划、部署选型和 Debug 三节。包含混部/分离比较、TTFT/TPOT 反向变化、GPU 降频、Xid、网络等三层监控。
- [AgentX - InferenceXv3: Does CUDA Moat Hold up in Agentic Inferencing?](https://newsletter.semianalysis.com/p/agentx-inferencexv3-does-cuda-moat) — **首读·2026-08-24·第三方实测**。完整母篇。重点读 Agentic Workloads、SGLang/Dynamo 优化、Methodology、Detailed Telemetry。学习会话回放、子 Agent 突发、缓存生命周期、路由和控制面开销；略读硬件商业比较。
- [AgentX 完整技术版](https://inferencex.semianalysis.com/blog/agentx-inferencexv3-does-cuda-moat) — **母篇备用**。与上一条为同一来源，不重复阅读；抓取页面曾显示 unofficial deployment 提示，优先以 SemiAnalysis 原发布为准。 [中文完整母篇](https://inferencex.semianalysis.com/zh/blog/agentx-inferencexv3-does-cuda-moat)（同一来源，中文伴读优先）。
- [AgentX Methodology and Datasets](https://inferencex.semianalysis.com/infx/agentx) — **数据集入口**。区分 session、turn、request、subagent 的分母和不同上下文数据集；与原发布互证。
- [DeepSeek V4 Pro：GB200 vs GB300 机架级分离部署](https://inferencex.semianalysis.com/zh/blog/deepseek-v4-pro-agentx-gb200-vs-gb300-disagg) — **母篇短文·可跳过**。冷 Prefill 突发时首字延迟与生成速率分化。
- [DeepSeek V4 Pro: B200 vs B300 and the KV Cache Working Set](https://inferencex.semianalysis.com/blog/deepseek-v4-pro-agentx-b200-vs-b300-kv-working-set) — **母篇短文·可跳过**。缓存工作集容量与多级缓存命中拐点。 [中文版](https://inferencex.semianalysis.com/zh/blog/deepseek-v4-pro-agentx-b200-vs-b300-kv-working-set)。文中两组工作集约 4300 万和 2200 万 token，注意测试并发数也不同。
- [MiniMax M3: Why B200 and B300 Beat Their Rack-Scale Counterparts](https://inferencex.semianalysis.com/blog/minimax-m3-agentx-b200-b300-vs-rack-scale) — **母篇短文·可跳过**。路由器与并行实现会限制机架规模的性价比；不是普适硬件排名。
- [KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider](https://arxiv.org/abs/2506.02634) — **新增·2025-06·生产 trace 论文**。阿里云通义服务集群真实请求轨迹；看时间局部性、缓存需求与负载感知缓存。
- [A Year in LLM Serving: Workload Evolution, Caching and Load-Balancing](https://arxiv.org/html/2608.13573v2) — **新增·2026-09·生产 trace 论文**。Jon Durbin / Chutes，长周期真实生产数据，补足单个 AgentX 数据集的代表性限制。
- [Cerebrium: LLM Serving Goodput Under Latency SLOs](https://cerebrium.ai/resources/llm-serving-goodput-latency-slos) — **2026-10·厂商解释**。定义达标请求吞吐、负载扫描和 SLO；辅助阅读，不是首要生产证据。
- [An AI-agent cold-tuned our GLM-5.2 serving. Human engineering leveled it up for real production traffic](https://fparisio.substack.com/p/an-ai-agent-cold-tuned-our-glm-52) — **新增·2026-07·工程案例**。Francesco Parisio 等；自动调参与真实派生流量的表现差异，核对调参目标和流量分布。
- [Modal: How to serve trillions of tokens for trillion-parameter coding agents](https://modal.com/blog/trillion-tokens-trillion-parameters) — **新增·2026-09·首读·生产**。缓存亲和性和会话热点的冲突、并发子会话拆分与多副本路由。
- [Anyscale: Migrating our Claude Code traffic from Opus to self-hosted GLM](https://anyscale.com/blog/migrating-claude-code-traffic) — **新增·2026-12-10·首读·生产**。使用实际 Coding Agent 流量验证自建 GLM；关注 MLA 缓存复制和并发瓶颈。
- [Nebius: Routing is the difference between scaling and stalling](https://nebius.com/blog/posts/routing-is-the-difference-between-scaling-and-stalling) — **新增·2026-02·实测**。Dylan Bristot，用工具调用和增长的上下文轨迹验证路由。
- [Baseten: 2x faster inference with KV cache-aware routing](https://www.baseten.co/blog/how-baseten-achieved-2x-faster-inference-with-nvidia-dynamo/) — **新增·2025-10·实战**。与 Dynamo 集成的缓存感知路由。
- [Ray Serve: Reduce LLM Inference Latency by 60% with Custom Request Routing](https://www.anyscale.com/blog/ray-serve-faster-first-token-custom-routing) — **新增·2025-09·实战**。如何将前缀亲和引入路由并处理负载分布。
- [Prefix cache, not throughput: 14 days serving Qwen3.8-27B NVFP4 to production agents on two RTX 5090s](https://huggingface.co/blog/pavle-scalably/qwen3-8-27b-nvfp4-production-agents-rtx-5090) — **新增·2026-09·小规模生产案例**。实际长短请求分布、命中率和资源约束；消费级双卡经验不可直接照搬多机。
- [NVIDIA Dynamo: Full-Stack Optimizations for Agentic Inference](https://docs.nvidia.com/dynamo/v1.2.1/digest/agentic-inference) — **新增·官方工程**。多轮请求路由、优先级和跨层优化，按同版本复现。

**伴读问题：** 开环到达率与闭环并发分别模拟什么？Goodput 的成功标准、分母和单位是什么？固定长度基线与真实回放如何结合？是否需要按长度、优先级或缓存特性分池？

---

## 3. 现代模型架构、复合 KV 池与容量算账

**目标：** 区分权重、每 Token KV、索引缓存、每请求循环状态和临时内存，理解不同生命周期导致的资源约束。

- [Unified Memory in SGLang: One Arena for Every Token Lifetime](https://www.lmsys.org/blog/2026-11-11-unified-memory/) — **首读·2026-11-11·官方设计**。Full/SWA/循环状态共享 arena；静态分池、碎片和移动成本。查启用条件与模型支持。
- [How GLM5.3 Sparse Attention Affects HBM Memory Usage](https://newsletter.semianalysis.com/p/sparse-savings-persistent-demand-inside-glm53) — **首读·2026-09-28·原始发布**。Lightning Indexer、稀疏 MLA、IndexShare，区别容量与带宽。可能有订阅限制。
- [GLM5.3 稀疏注意力技术版](https://inferencex.semianalysis.com/blog/sparse-savings-persistent-demand-inside-glm53) — **上一条备用**。公开技术部分，不作为独立证据。 [中文版](https://inferencex.semianalysis.com/zh/blog/sparse-savings-persistent-demand-inside-glm53)；优先读稀疏注意力、IndexShare 与缓存层次相关章节。
- [HiSparse: Turbocharging Sparse Attention with Hierarchical Memory](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/) — **首读·2026-04·官方实测**。稀疏访问与保留历史的矛盾、热缓冲区和主机内存换入。低并发可能负优化。
- [XM-Sparse: High-Throughput Sparse-Attention LLM Serving over Scale-up Memory Pools](https://arxiv.org/abs/2611.22280) — **2026-11-17·论文**。热 KV buffer 和 K-index 占用、内存池及不同访问模式。 [HTML 全文 v1](https://arxiv.org/html/2611.22280v1)。
- [SGLang and Miles Add Day-0 Support for Kimi K3](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support/) — **首读·2026-07·官方设计**。KDA 固定循环状态与 MLA 每 Token 状态、前缀树 checkpoint、写时复制、状态捐赠、ReplaySSM 和阶段异构并行。
- [罗西的思考：KDA 对 AI Infra 的挑战与各家应对](https://www.cnblogs.com/rossiXYZ/p/23505200) — **2026-11·中文源码**。先看状态恢复和共享边界，再对照 SGLang/vLLM 实现。
- [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41/) — **2026-09·官方设计**。跨层共享、压缩 KV、SWA bounded replay 和 Engram 放置；关注重放正确性与精度假设。
- [AMD ATOM: DeepSeek-V4.1 native paged runtime](https://rocm.docs.amd.com/projects/atom/en/main/deepseek_v41_runtime.html) — **新增·源码手册**。从另一个引擎验证压缩/滑窗缓存、尾部重放和分块执行的原理。
- [罗西的思考：Kimi K3 Attention Residuals 完整梳理](https://www.cnblogs.com/rossiXYZ/p/23593644) — **2026-11·中文源码**。跨层残差状态和集合通信实现。
- [Cloudflare: Smaller, faster, safer — running Kimi and GLM at scale](https://blog.cloudflare.com/smaller-faster-safer-models/) — **生产实录**。量化、缓存与实际部署权衡；和后续事故披露一起读。
- [InferenceX 模型架构库](https://inferencex.semianalysis.com/zh/model) — **二级参考**。精确规格以模型官方报告及 config.json 为准。
- [SGLang 官方文档与 Cookbook](https://docs.sglang.io/) — **动态入口**。查当前版本模型支持、运行参数及硬件条件。

**伴读问题：** Full KV、SWA KV、MLA latent、稀疏索引及循环状态分别如何增长？TP 下是切分还是复制？逻辑前缀命中与可恢复状态是否等价？池满、碎片和 CUDA OOM 是不同问题吗？

---

## 4. P/D 分离与混部：配比数学、拓扑与动态伸缩

**目标：** 按模型、流量分布、缓存、延迟目标、并行策略、GPU 与网络匹配阶段服务率，不迷信固定卡数和比例。

- [Together with SGLang: Best Practices for Serving DeepSeek-R1 on H20-96G](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/) — **新增·2025-09·首读·生产**。蚂蚁集团的分阶段并行、服务等级、专家并行规模、投机解码和轻量诊断；关注故障域和硬件差异。虽非最新模型，实践价值高。
- [Optimizing DeepSeek-V4.1 on H200 with SGLang PD Disaggregation](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization) — **首读·2026-11-10·工程实测**。蚂蚁国际 AI Infra；定位 P/D 瓶颈、Indexer 优化、Prefill chunk 变化对 Decode 活跃并发及 TPOT 的影响，附 PR 和命令。正文日期不同于 URL。
- [Luchang-Li：SGLang PD 分离流程细节](https://blog.csdn.net/u013701860/article/details/151795035) — **2025-09·中文源码与数学**。吞吐比较与阶段差异化优化，注意理想吞吐、无 SLO 等假设。
- [SLO-Aware Compute Resource Allocation for Prefill-Decode Disaggregated LLM Inference](https://arxiv.org/abs/2603.04716) — **新增·2026-03·首读·论文**。Luchang Li 等。从实测阶段吞吐、传输开销和 TPOT 约束反推副本数量，验证配比。
- [dstack: Benchmarking Prefill–Decode ratios: fixed vs dynamic](https://dstack.ai/blog/benchmarking-pd-ratios/) — **新增·2025-09·实测**。8×H200、SGLang、gpt-oss-120b；不同负载与并发比较 3:1、2:2、1:3。
- [Beyond the Buzz: A Pragmatic Take on Inference Disaggregation](https://research.nvidia.com/publication/2025-06_beyond-buzz-pragmatic-take-inference-disaggregation) — **新增·2025-06·系统研究**。广泛设计点研究、rate matching、动态扩缩容与吞吐/交互性前沿。
- [Ishan: Rate Matching For Optimal P/D Disaggregation Ratio](https://ishan.rs/rate-matching-disaggregation/) — **新增·2025-11·个人技术笔记**。阶段 token throughput 与请求服务率换算，按延迟目标倒推配比。
- [Deploying Kimi K2 with PD Disaggregation and Large-Scale Expert Parallelism on 128 H200 GPUs](https://www.lmsys.org/blog/2025-07-20-k2-large-scale-ep/) — **2025-07·Mooncake 团队实测**。百卡 MoE 的 P/D 分离、网关和宽专家并行；结合固定长度压测条件。
- [Comprehensive Study of H800x104 DGX SuperPod Disaggregation Strategy in SGLang v0.4.8](https://huggingface.co/blog/yiakwy-xpu-team/h800x104-disagg-serving-on-sglang) — **新增·2025-07·工程实测**。大规模 H800 部署拓扑与阶段 Goodput；版本较旧但有工程价值。
- [Modular: Prefill-decode disaggregation](https://handbook.modular.com/inference-optimization/prefill-decode-disaggregation/) — **手册**。阶段分工与传输成本基本直觉。
- [SGLang: PD Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation) — **官方**。机制和启动参数，按实际版本对照。
- [llm-d: Disaggregated Serving 架构](https://github.com/llm-d/llm-d/blob/main/docs/architecture/disaggregation/pd-disaggregation.md) — **官方**。拓扑、路由、TP 与配比实例；具体比例只在对应约束下成立。
- [llm-d: Disaggregated Serving Operations (SGLang)](https://llm-d.ai/docs/operations/disaggregation/sglang) — **新增·官方**。bootstrap 协议、路由及本地 Prefill 限制。
- [NVIDIA Dynamo Planner v1.3.0](https://docs.nvidia.com/dynamo/v1.3.0/components/planner) — **官方**。延迟/负载感知扩缩容，动态阶段匹配、初始化延迟和缩容摘流。
- [Dynamo × SGLang backend](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/backends/sg-lang/overview) — **官方**。集成能力、版本与依赖。
- [AKS: Scaling multi-node LLM inference with NVIDIA Dynamo (Part 2)](https://blog.aks.azure.com/2026/01/22/dynamo-on-aks-part-2) — **新增·2026-01·Kubernetes 实践**。用 profiler 和 planner 将延迟目标变为弹性控制。
- [TaiChi: Prefill-Decode Aggregation or Disaggregation? Unifying Both for Goodput-Optimized LLM Serving](https://arxiv.org/abs/2508.01989) — **2025-08·论文**。混部、分离在不同延迟目标下的优势区间。
- [DolphinRouting: Cluster-Level Binary Routing for Disaggregated LLM Inference Serving](https://arxiv.org/abs/2610.40292) — **2026-10-29·论文**。基于原始输入、缓存调整后计算长度和解码需求选择请求路径；研究方案非默认能力。 [HTML 全文 v1](https://arxiv.org/html/2610.40292v1)。
- [TokenScale: Timely and Accurate Autoscaling for Disaggregated LLM Serving with Token Velocity](https://arxiv.org/abs/2512.03416) — **新增·2025-12·论文**。阶段速率、背压的领先指标与突发时资源转换。
- [UnifiedKV: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving](https://arxiv.org/abs/2612.15197) — **2026-12-09·预印本**。P/D HBM 需求互补，跨阶段借用显存；区分同节点高速互联和跨机，论文倍率不是线上预期。 [HTML 全文](https://arxiv.org/html/2612.15197)。
- [Heterogeneous CPU + GPU EPD Disaggregation to Boost VLM Serving](https://www.lmsys.org/blog/2026-06-01-hetero-epd/) — **2026-05-29·实测**。Intel/SGLang，多模态编码/预填充/解码分离及设备感知路由。
- [NVIDIA: When to Use Encode-Prefill-Decode Disaggregation](https://developer.nvidia.com/blog/when-to-use-encode-prefill-decode-disaggregation-to-accelerate-multimodal-model-serving/) — **2026-09·实测**。图片处理、编码、传输、生成时间；收益取决于负载。
- [llm-d vs NVIDIA Dynamo vs AIBrix](https://www.cloudraft.io/blog/llm-d-vs-nvidia-dynamo-vs-aibrix) — **2026-10·补充**。第三方控制面选型观点，需与官方文档对照。

**伴读问题：** 如何以达标服务率匹配阶段？如何考虑输入长尾、prefix 命中、Decode 活跃序列长度、传输、伸缩冷启动？为何只看 P/D 副本数或 GPU 利用率无法定位比例失衡？

---

## 5. 生产事故、跨机传输、可靠性与正确性

**目标：** 理解远端写操作、请求取消、缓存所有权、控制面握手和数据面的生命周期。区分已确认事故、用户求助、开放 Issue、论文和实验 PR。

- [Cloudflare: Cross-request KV cache exposure in the GLM-5.3 Workers AI model, and our remediation with SGLang](https://blog.cloudflare.com/kv-cache-exposure-remediation/) — **首读·真实生产事故·2026-10-26 披露**。事故时间 2026-08-27 至 09-09。关注拒绝路径、客户影响和修复验证。
- [SGLang security update: improving request isolation](https://www.lmsys.org/blog/2026-10-26-cf-security/) — **同一事故的上游视角**。区分实际生产暴露的请求拒绝问题和调查中的相关在途 RDMA 写入/延迟释放竞态；学习缓存所有权、取消传播、回归验证与关联 PR。仅作防御及正确性学习。
- [AWS 中国：750B MoE 模型从自建 RoCE 集群迁移至 AWS EFA](https://aws.amazon.com/cn/blogs/china/750-b-moe-model-roce-cluster-migration-aws-efa/) — **2026-06·客户需求驱动实测**。GLM-5.1-FP8 2P2D。区分流水线激活、MoE all-to-all 和 KV 传输三种流量，理解网络拓扑约束。
- [执笔论英雄：SGLang PD 分离单节点通信方式](https://aicoding.csdn.net/6a686cfb662f9a54cb951c60.html) — **2026-07·中文工程笔记**。源码安装、Mooncake、单机通信路径；具体带宽和降级条件需验证，未确认 Gemini 所述 24 节系列。
- [DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference](https://arxiv.org/abs/2602.21548) — **2026-02·论文与瓶颈实测**。P 侧存储网卡因历史 KV 加载拥塞而 D 侧闲置；学习问题刻画和数据路径设计。 [HTML 全文 v1](https://arxiv.org/html/2602.21548v1)；如需最新修订，以摘要页版本列表为准。
- [Cloudflare: Open-sourcing Infire — Lessons from building an inference engine in Rust](https://blog.cloudflare.com/open-sourcing-infire/) — **2026-12-11·工程实录**。自建引擎探索、执行与调度边界，作为 SGLang 的外部参照。
- [Cloudflare: How we built the most efficient inference engine for Cloudflare's network](https://blog.cloudflare.com/cloudflares-most-efficient-ai-inference-engine/) — **新增·2025-08·工程实录**。裸机和隔离运行时性能实验，与 Infire 后续文章结合。
- [Discussion #29150: DeepSeek-V4-Pro P/D deployment](https://github.com/sgl-project/sglang/discussions/29150) — **用户部署求助**。多机分离启动与握手问题；不能将讨论中的猜测当已确认根因。
- [Issue #16832: PD disagg metrics are always zero](https://github.com/sgl-project/sglang/issues/16832) — **监控盲区报告**。先确认指标真的记录和采集，再判断是否有传输。
- [sglang-omni #1760: Prefill/Decode Disaggregation Roadmap](https://github.com/sgl-project/sglang-omni/issues/1760) — **2026-08·路线图与测量**。负载特征变化如何改变阶段工作量；不是已确认生产事故。
- [Issue #54232: sgl-router Router-to-worker TLS regression report](https://github.com/sgl-project/sglang/issues/54232) — **2026-11-30·开放报告**。跨安全域的传输保护及版本回归检查；确认当前修复状态。
- [PR #55694: qwen4-exp looped execution](https://github.com/sgl-project/sglang/pull/55694) — **2026-12-06·开放 PR**。实验性功能代码审查，不是正式模型的生产事故。
- [OrcaRouter: Qwen4-Exp Looped Execution and a State Bug](https://www.orcarouter.ai/blog/looped-qwen4-35b-a3b-sglang-leak) — **2026-12-08·二级分析**。结合上面 PR 验证循环状态的正确性问题。
- [SGLang PR #8846: PD disaggregation with Prefill PP](https://github.com/sgl-project/sglang/pull/8846) — **新增·已合并 PR**。P/D 不同流水线或张量拓扑的兼容和验证。
- [Pipeline Parallelism Roadmap 2026 Q4 #43885](https://github.com/sgl-project/sglang/issues/43885) — **2026-10·路线图**。追踪 PP×PD、跨层传输、握手一致性和组合限制。

**伴读问题：** 缓存页可回收与远程写完成为何不同？取消如何传播？握手、预分配、在途传输、Decode waiting 的积压各有哪些可能解释？如何确认故障修复？

---

## 6. 高阶性能优化：HiCache、CUDA Graph、投机解码与全栈

**目标：** 理解优化依赖的瓶颈、收益区间、额外开销及负优化边界。

- [SGLang HiCache: Fast Hierarchical KV Caching with Your Favorite Storage Backends](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/) — **首读·2025-09·生产反馈与实测**。HBM/DRAM/外部存储缓存层次、回加载和写入；Novita、蚂蚁和官方 benchmark 是不同证据，不能合并数字。
- [SGLang HiCache Best Practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices) — **新增·官方**。回加载、写入、预取、容量、后端；负优化代价。
- [Advanced CUDA Graph Techniques in SGLang](https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph/) — **2026-08·官方设计**。Runner/backend、Full、Breakable、Piecewise Graph 和 Prefill 图捕获；padding 和显存权衡，不预设默认启用。
- [The next generation of speculative decoding: DFlash and Spec V2](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/) — **2026-06·官方实测**。Modal/Z Lab/SGLang，草稿并行、验证、主机开销；比较高低并发接受长度和额外计算。
- [罗西的思考：Kimi K3 Multi-Token Prediction（MTP / EAGLE-3）](https://www.cnblogs.com/rossiXYZ/p/23686026) — **2026-11·中文源码**。区分训练目标、草稿模型和线上投机验证。
- [SGLang Powers Beam in Production](https://www.lmsys.org/blog/2026-10-16-beam/) — **2026-10·综合工程案例**。模型架构、异构 P/D、缓存、量化、投机解码等功能的组合与约束。

**伴读问题：** PCIe/主存/存储 I/O 何时抵消缓存收益？更大 batch 为何改变投机解码价值？CUDA Graph 如何影响常驻内存？怎样同时验证性能和正确性？

---

## 7. 长期关注的作者与工程阵地

- [BBuf](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS)：排障技能库、性能分析、PR 证据；按问题选读。
- [赵晨阳：Awesome-ML-SYS-Tutorial](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial)：中文 SGLang 与 AI Infra 源码系列。
- [Luchang-Li：vLLM/SGLang 专栏](https://blog.csdn.net/u013701860/category_12930345.html)：源码和配比推导；与其 P/D 论文结合。
- [罗西的思考：博客园主页](https://www.cnblogs.com/rossiXYZ/)；[KDA 对 AI Infra 的挑战](https://www.cnblogs.com/rossiXYZ/p/23505200)：由已核实文章进入作者的模型结构、系统工程与源码连载。
- [HaoyangPing：SGLang 源码完全拆解（十二）](https://pinghaoyang.com.cn/articles/insights/posts/sglang-disaggregation/)：**新增**，2026-09，分离队列、目标页分配和跨实例传输；沿系列读其他模块。
- [Ishan：Rate Matching](https://ishan.rs/rate-matching-disaggregation/)：**新增**，部署算账个人笔记。
- [LMSYS 工程博客](https://www.lmsys.org/blog/)：维护者及合作伙伴的一手设计与实现。
- [SGLang Issues](https://github.com/sgl-project/sglang/issues) / [Discussions](https://github.com/sgl-project/sglang/discussions)：按 disaggregation、retract、bootstrap、prealloc、cache eviction、timeout、hang、OOM、regression、metrics 搜索，再追修复 PR。
- [SemiAnalysis / AgentX](https://newsletter.semianalysis.com/p/agentx-inferencexv3-does-cuda-moat)：跨引擎实测与真实流量，商业比较须检查假设。
- [Databricks](https://www.databricks.com/blog/reliable-llm-inference-scale)、[Modal](https://modal.com/blog/trillion-tokens-trillion-parameters)、[Anyscale](https://anyscale.com/blog/migrating-claude-code-traffic)、[Cloudflare](https://blog.cloudflare.com/open-sourcing-infire/)：从已核实生产实录反向关注作者、团队与后续复盘。
- [awesome-inference-engineering](https://github.com/0xmsu/awesome-inference-engineering)：新兴全景索引，查漏补缺，不等于所列资源均已独立核验。

### 待核验线索（不纳入正式推荐）

以下线索尚未获得支持原对话内容的原文，保留以便后续检索，不判定为不存在。

- Luchang-Li：《SGLang Qwen3/kimi-k3 Hybrid Linear Mamba KV Cache 管理》[候选](https://blog.csdn.net/u013701860/article/details/163559616)；抓取失败。
- Luchang-Li：《DeepSeek v4.1 flash SWA bounded replay 源码剖析》[候选](https://blog.csdn.net/u013701860/article/details/169255164)；抓取失败，已有 AMD 与 SGLang 官方替代。
- 知乎：手抓饼熊（Mooncake/MemServe/CachedAttention）、极客博哥（PD 架构）、Chayenne Zhao（Chunked Prefill）、进击的Bruce（源码笔记）、刀刀宁（线上优化）。尚未确认作者主页和代表作的一一映射，不编造链接。
- 执笔论英雄的 24 节完整笔记：仅核实单节点通信文章，未核实系列总数及全部链接。

## 8. 避免形成错误的排障反射

以下不是新的绝对规律，而是对原 Gemini 记录的关键修正。

| 原始简化判断 | 应建立的判断方式 |
| --- | --- |
| P 队列涨就说明 P 实例少 | 先区分队列阶段；冷输入、路由倾斜、D 端预分配、传输或取消均可造成积压。结合阶段吞吐、有效输入量和 D 侧水位排除其他解释。 |
| D alloc 延迟高就是显存满 | 可能是缓存页、准入、状态槽位、碎片、调度或同步；查计时范围和分配器。 |
| token usage > 0.9 就健康，低于 0.9 就过度保守 | 是特定离线满载吞吐的经验。线上需要突发余量，混合状态池也不能套同一阈值。 |
| P/D 分离必须异构并行才有收益 | 特定理想 raw throughput 推导成立，不代表 Goodput。即使同并行配置，隔离干扰也可能改善延迟；不存在通用卡数门槛。 |
| P 总是低 TP 多副本，D 总是高 TP 少副本 | 由模型、上下文、KV 复制、计算、带宽、网络、SLO 决定；实战报告的并行组合可能相反。 |
| 稀疏注意力不省任何显存 | Top-k 读取与保留历史不同；压缩表示、索引、卸载、量化、分片均影响容量。 |
| 静态分池必然 OOM | 当状态需求偏离预设时可能单池紧张；区分准入拒绝、回收重算和物理 CUDA OOM。 |
| v0.5.4 起指标前缀一定是 sglang_ | 第三方指南和官方文档/源码示例存在差异。以实际 /metrics、对应 commit 的 collector 和 Grafana 查询为准。 |
| TTFT/TPOT/ITL 可互换，Goodput 是唯一指标 | 首字延迟、请求平均 Token 耗时、逐间隔分布不同。Goodput 要明确请求或 Token 单位、达标条件、超时分母；还需考虑可靠性、质量与成本。 |
| Cloudflare 生产暴露就是在途 RDMA 写穿缓存 | 原披露区分实际请求拒绝路径与调查发现的相关生命周期竞态；都值得学，但不能混写根因。 |
| 固定长度压测无价值 | 是可控基线；真实回放补充多轮依赖、长尾、突发、缓存及控制面负载。两者互补。 |

## 9. AI 伴读指令（每篇资料可复用）

> 只学习指定原文（必要时沿其引用、源码与修复 PR 扩展），不要泛泛摘要。首先说明来源类型、版本、硬件、负载、比较基线及实验目标；提取反直觉结论与成立边界。将配置、请求生命周期、内部资源状态、外部监控指标和客户体感串为可验证的因果链，区分已观测、推断和待证伪。每个异常至少给出两个竞争解释与区分证据。新术语写全称，归入认知层级。每次只深入一个独立课题，最后给出一到两道虚构但现实的监控/故障诊断题，等我答完再复盘。不要把虚构题称为真实事故，不把论文或开放 PR 当已部署事实。若缺原文、依赖图或版本，应明确缺口而非脑补。

## 本版整理说明

2026-12-12 补充：与 Gemini 导出的完整目录逐条比较（64 个不同超链接），已合并 10 个缺失的精确链接形式，包括中文翻译、论文 HTML 全文、归档文档源码、CI 技能及作者主页。它们是同源或延伸入口，不重复增加 96 条章节资源计数。两篇未成功抓取的 CSDN 原文继续保留为待核验线索；不因原文给出 URL 就视为已核实。

依据 Gemini 多轮记录，使用网页检索和 Exa 的多方向搜索、原文/摘要抓取互证，额外扩充真实流量、生产运维、配比数学及源码。正式资源至少找到可读正文、摘要、源码或仓库内容；没有逐篇完整精读所有长文，也没有运行部署。部分网站在某个渠道不可读，使用替代渠道并优先原发布。关注 2025–2026，保留少量稍旧但直接有价值的工程实践。动态链接、main 分支、开放 Issue 的状态以后可能变化。只维护 README，不预建目录，不存付费原文或公司内部数据。
