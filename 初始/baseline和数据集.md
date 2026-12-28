baseline：iclr2027的EvoRubric、HarnessRL这种Rubric RL方法，以及CM2这种agentic方法比较
数据集：BFCL-V4、HealthBench、tau2-bench这种大家常用的
RQ1： 一套评分更准确的 rubric，是否一定能带来更好的 RL 训练效果？
RQ2： Rubric 的训练价值是否具有阶段性？对于同一个模型，训练早期和后期最有效的 rubric 会不会有所不同？
RQ3： 能否通过 RSI，让模型根据历史训练中的实际收益，自适应地优化 rubric，从而提升模型的泛化能力，并缓解 reward hacking？
RQ3后面如果正向的话，可以考虑训个比如改进器这样的小组件，然后证明下泛化性？