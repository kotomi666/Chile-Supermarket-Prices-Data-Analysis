[README.md](https://github.com/user-attachments/files/36914389/README.md)
# 智利七家超市的线上价格与促销分析

**Chile Supermarket Prices · Retail Analytics** &nbsp; / &nbsp; 2026 年 11 月  
Python · pandas · Matplotlib · scikit-learn · XGBoost · imbalanced-learn

[查看完整 Notebook](./Chile_Retail_Analytics_V3.ipynb)　·　[浏览可视化](./results_v3/figures/)　·　[查看结果表](./results_v3/)　·　[数据来源](#数据来源与署名)

**当一家超市的价格中位数是另一家的两倍多，顾客购买同样的商品也会多付一倍吗？**  
Jumbo 与 aCuenta 的全目录价格中位数相差 **115.5%**。把范围缩小到五家零售连锁都展示的 **846 款**单件报价后，中位数差距降至 **13.0%**。每款各计一件，整篮价差为 **11.53%**。这三个数字对应不同的定价问题。

![五家零售连锁全目录与共同商品价格中位数，以及同款篮子相对 aCuenta 的总价差异](./results_v3/figures/04b_retail.png)

| 线上商品记录 | 连锁超市 | 已登记品类 | 观察到的促销 | 促销降价率中位数 |
|---:|---:|---:|---:|---:|
| 76,581 | 7 | 13 | 9,787（12.78%） | 20.0% |

## 业务问题与分析设计

以智利比价应用 Bacán 的商品目录为基础，为定价、品类和运营团队分别回答三个问题。金额以智利比索（CLP）计。观察单位为连锁超市与店内商品 ID 的组合，同款在不同连锁分别计数。

| 业务问题 | 方法 | 可核查的产出 |
|:--|:--|:--|
| 哪些商品适合跨店比价？ | 条码匹配、包装核验、零售与批发分组、同日敏感性检查 | [比较口径与结果](./results_v3/28_comparable_baskets.csv) · [846 款逐项报价](./results_v3/29_retail_quotes.csv) |
| 哪些品类促销覆盖广，哪些降价深？ | 分开计算展示份额、促销比例、降价率与降价额中位数 | [98 个连锁与品类组合](./results_v3/09_chain_category.csv) · [跨店展示 Top 20 图册](./results_v3/14_coverage_atlas.pdf) |
| 复核人力有限，先检查哪些商品？ | 按商品分组切分，比较四个分类器与两种类别不平衡处理方案 | [复核预算模拟](./results_v3/25_review_budget.csv) · [分连锁评估](./results_v3/20_chain_metrics.csv) |

## 关键发现

### 01　定价需要同一组商品和购买条件

aCuenta 在 846 款中有 **596 款**为最低或并列最低价。Líder 和 aCuenta 的共同商品价格中位数均为 2,000 CLP，但 Líder 整篮高出 40,540 CLP。进一步限定为 11 月 24 日核价、且五家均无已知 404 标记后，样本缩至 118 款，五家总价排序保持一致。共同商品偏向广泛铺货的品牌，整篮也没有按销量加权。

Alvi 与 Central Mayorista 属于批发渠道，另以 1,143 个共同条码比较。对照原始包装可发现，同一码的 900 毫升食用油，一家可能按瓶报价，另一家按 15 瓶整箱报价。采购时应同时核对单件价与最低起购量。

### 02　用覆盖率安排核查范围，用折扣深度检查毛利风险

Jumbo 的酒类有 **1,008 款**促销，覆盖率 29.53%，典型降价率 21.90%。美妆个护覆盖率较低，为 19.47%，降价率中位数却达到 24.66%。前者适合优先排查促销商品能否正常购买，后者应先结合成本核验折后毛利。快照中没有销量或采购成本，不能据此认定活动盈利。

![七家连锁各品类促销覆盖率，空白组合与真实零值分别表示](./results_v3/figures/06_promo.png)

[降价深度热力图](./results_v3/figures/07_depth.png)　·　[价格与折扣云雨图](./results_v3/figures/03_distributions.png)　·　[品牌展示分布](./results_v3/figures/08_brands.png)

### 03　先验证库存信号，再决定补货

只有三家连锁提供库存状态。Líder 的 4,456 条缺货记录中，**4,035 条集中在 11 月 24 日核价批次**。两个核价日期涉及不同商品，无法解释为同一批商品在三天内发生库存下滑。建议对同一组商品复查页面、接口和后台库存，确认缺货后再安排补货。

[库存批次](./results_v3/30_stock_by_batch.csv)　·　[字段质量审计](./results_v3/01_field_audit.csv)　·　[各连锁缺失分布](./results_v3/figures/01_missing.png)

## 机器学习实验

**任务**　在当期价格或促销标记待核实的场景下，用商品基础属性为人工复核排序。如果原价与现价均准确可用，直接比较价格即可。本实验未验证未来促销预测。

- **防止泄露**　原价是否存在与目标标签完全一致。排除价格、折扣及其缺失标记、库存、日期、品牌与商品 ID 等信息。只用连锁、品类和名称中固定提取的规格与商品属性，共 79 个编码特征。
- **分组切分**　已知条码按条码分组，缺码按规范化名称分组。训练、验证、测试分别为 53,607、15,316、7,658 条。编码器只在训练样本上拟合。
- **两组对照**　A 组保留原分布，按验证 ROC-AUC 选参，再用验证 F1 定阈值。B 组只在训练数据上用 SMOTE 平衡至 1∶1，按验证 F1 联合选择参数和阈值。SVM 在内部训练折独立采样，外部验证与测试数据保持原分布。

### 测试集表现

| 模型 | A 组 ROC-AUC | A 组 F1 | B 组 ROC-AUC | B 组 F1 |
|:--|--:|--:|--:|--:|
| XGBoost | 0.7719 | 0.3740 | 0.7623 | 0.3567 |
| **随机森林** | **0.7798** | **0.3805** | **0.7718** | **0.3706** |
| 逻辑回归 | 0.7095 | 0.3176 | 0.7061 | 0.3094 |
| 线性 SVM | 0.7082 | 0.3170 | 0.7065 | 0.3091 |

**如果只能复核 10% 的商品**，A 组随机森林在 766 条候选中命中 295 条，精确率 **38.51%**，约为随机抽取的 **3.02 倍**。B 组随机森林命中 278 条，只使用连锁信息的基准命中 132 条。A 组仍漏掉 682 条真实促销，适合辅助排序，低分商品仍需随机抽查。

**如果按验证阈值自动提报**，B 组随机森林少误报 135 条，同时多漏报 50 条。当前阈值下，当单次漏报损失超过单次误报成本的 2.70 倍时，A 组的模拟总损失更低。业务上线前需用真实成本重新选择阈值。

<details>
<summary><strong>展开查看 ROC、精确率–召回率曲线及配对区间</strong></summary>

![两组测试集 ROC 和 PR 曲线](./results_v3/figures/14_roc_pr.png)

![按商品组进行 300 次配对重抽样得到的 B 减 A 指标差异](./results_v3/figures/16_paired.png)

随机森林的 F1 差值为 −0.0099，95% 配对抽样区间为 [−0.0224, 0.0040]，包含零。AP 差值的区间为 [−0.0304, −0.0069]，对 A 组排序表现的支持更明确。实验同时改变训练分布和选参准则，无法将变化全部归因于 SMOTE。

</details>

[完整指标](./results_v3/17_model_metrics.csv)　·　[34 组调参记录](./results_v3/18_tuning.csv)　·　[特征权重](./results_v3/19_feature_weights.csv)　·　[配对差异](./results_v3/27_paired_differences.csv)

## 如何复现

主入口为 [Chile_Retail_Analytics_V3.ipynb](./Chile_Retail_Analytics_V3.ipynb)，已内嵌执行结果。V3 延续 V2 的两组模型，补充了按渠道比价、批次核查、图表解读与行动建议。可以直接浏览，无需重跑训练。

1. 从 [Kaggle](https://www.kaggle.com/datasets/bacanapp/chile-supermarket-prices-7-chains-nov-2026/data) 或 [Zenodo](https://doi.org/10.5281/zenodo.24536923) 获取 CSV，保留文件名 `chile_supermarket_prices_2026-11.csv`，与 Notebook 放在同一目录。Parquet 是同一批数据，无需合并。
2. 在独立环境中安装依赖。项目使用 Python 3.13.5 和 Jupyter 执行。

```bash
python -m pip install -r results_v3/requirements.txt
python -m pip install jupyterlab
python -m jupyterlab Chile_Retail_Analytics_V3.ipynb
```

3. 选择相应 Python 内核，从头运行全部单元格。图表写入 `results_v3/figures/`，明细表与图册写入 `results_v3/`。中文图表需安装 Microsoft YaHei、Noto Sans CJK SC、PingFang SC 或 SimHei 中的任一字体。重新运行会更新同名结果文件。

## 使用边界

- 核价窗口为 2026 年 11 月 21–24 日，记录为连锁线上报价。没有门店级销量、交易量和客流。跨店展示覆盖 Top 20 只能用于比较商品可见度。
- 促销指可见的直接降价，单独发布的多件优惠未纳入。Unimarc 会员优惠可能采集不全，Alvi 在样本中没有促销正例。
- 描述统计保留原始缺失与全部行。只有模型副本将未知品类单列。标准 SMOTE 插值可能产生不对应实际商品的分数编码，合成样本只用于拟合。
- 下一步应使用多期快照做时间外验证，接入销售、毛利和促销日历后再评估促销增量收益。

## 数据来源与署名

数据由 [Bacán](https://bacan.lol) 采集，来自 Benjamin SV 发布的 [Kaggle · Chile Supermarket Prices, 7 Chains (Nov 2026)](https://www.kaggle.com/datasets/bacanapp/chile-supermarket-prices-7-chains-nov-2026/data)。[原始字段与采集说明（西班牙语）](https://zenodo.org/records/24536923/files/README.md)提供价格、条码、库存及渠道定义。

> SV, Benjamin (2026). *Precios de supermercados en Chile: 76.581 productos de 7 cadenas, noviembre 2026* (v1.0.0) [Data set]. Zenodo. [DOI 10.5281/zenodo.24536923](https://doi.org/10.5281/zenodo.24536923)

原始数据许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目在原数据基础上完成类型转换、派生指标、统计汇总、可视化、模型对照和中文解读。分析结论由本项目独立得出。
