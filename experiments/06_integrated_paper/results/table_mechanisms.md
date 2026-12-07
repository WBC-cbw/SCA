# Table 2. Mechanism evidence

| 问题 | 证据（数值） | 判定 | 数据源 |
|---|---|---|---|
| 对抗是否真的混淆了域 | DANN desync50: balanced 0.45->0.87, target 0.93；DANN desync100: balanced 0.44->0.91, target 0.94；CDAN desync50: balanced 0.52->0.73, target 0.82；CDAN desync100: balanced 0.53->0.65, target 0.66。λ_adv=0 对照：d50 GE@10k=34（无 GE=0）、d100 仅 transient 400 后回到 2。 | 判别器仍高准确率分开两域：对抗没有实现域不变；λ=0 也不是主要增益来源。 | A-E2 domain_diag.json；results/eval_controls/*_lam0.json |
| 熵加权是否把权重放在该放的样本上 | full 的 target_adapt 平均权重 w=0.94/0.98，预测熵 0.33/0.13 nats；attack 侧 confident-wrong(p≥0.9)=0.66/0.86；坍塌 epoch 数 d50=5.7、d100=35.3。 | 低熵主要来自过度自信的错误预测：权重集中在 confident-wrong 上，放大而非抑制坍塌。 | B-E3 results/entropy_weight_analysis.csv、collapse_summary.csv |
| 校准后熵权重是否带来收益 | 温度校准把 attack ECE 0.91/0.95 降到 0.029/0.031，权重 w=0.02/0.01，但 stable NTGE=8600/9467（CDPA 6333/9233，aug 1933/1333）；坍塌反而更多。 | 校准消除了“自信”，但没有把 NTGE 拉回来：失败不在权重选错样本，而在特征/决策本身。 | B-E5 results/calibration_summary.csv、summary.json |
| 真标签上界有多高 | Center-CMMD+oracle 5 seed：d50 stable 4320±1076（5/5），d100 8080±2985（2/5）；同协议 CDPA-MMD 5720/9540。 | 即便给真标签，类条件对齐也只改善 24%/15%，仍远差于零参数平移增广（1933/1333）。 | A-E3 results_center/summary_center_5seed.json |
| 位置锁定是否是三结构的普遍瓶颈 | 官方 CNN：s=0 acc 0.59% → s=10 0.42%，CE 7.9→47 nats；MLP 全程 acc≈0.41%、CE≈5.6；ResNet1D acc≈0.40%、CE 恒≈5.5。 | 只有 CNN 对平移有系统响应；MLP/ResNet 在 s=0 即接近随机，不能用来支持“位置锁定普遍存在”。 | 06 results/position_sensitivity.json、fig_position_sensitivity |
| 类条件对齐为何退化成全局对齐 | 源类原型两两余弦 0.977，目标原型 0.977/0.985；去全局均值后源原型 -0.004、目标样本 0.166/0.252；跨域同类原始 0.980，去均值后 0.309/0.185。 | 类信息存在但被公共分量淹没，类条件项实际拉向源域全局均值——这解释了 P-CMMD/Center-CMMD 的小幅收益。 | 04 results_oracle/collinearity.json |
| 增广与 MMD 各贡献多少 | stable NTGE（no aug→aug）：MMD-only 6333/9233 → aug+MMD 1933/1333；no-MMD 3233/9967（aug only）vs Source Only 10000/10000。 | d50 增广单独已把 stable 从 10000 降到 3233，MMD 再降到 1933；d100 增广单独几乎无效（9967），必须叠加 MMD 才到 1333。两档都显示「增广是主增益，但 d100 的跨域仍需要 MMD」。 | 06 results/aug_2x2_summary.json、fig_aug_before_after |
| 适应轨迹是否值得计入成本 | CDPA-MMD stable NTGE @50/500/5k/45k = 8400/7333/7533/6333（d50）；N_total@GE=1 = 5233（500 条）vs 50700（45k 条）。 | 少量目标轨迹（500 条）已接近全量适应的 NTGE，全量 45k 的 N_total 高一个数量级。 | C-E4 tables_budget.csv |
| 同域改配方能否追上 | Source Only 同域 0 GE=0? d50 stable 10000（0/3）、d100 10000（0/3）；CDPA 9233（1/3）。 | 跨分布的 Source Only 完全失败，说明任务本身有域差，不是训练不足。 | 06 tables_main.md |
