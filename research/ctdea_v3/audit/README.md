# V3 独立审查：价格序列复现、企业行动与识别边界

**范围：通过价格口径的可复现诊断；不支持永久因子、基金管理能力或可交易的绩效优势。** 美国是外部市场，但仍是已公开的历史资料；A 股 2024–2025 是向后切开的验证段，不是冻结后才发生的前瞻实验。没有做同一次模型的实盘回测。

## 独立复现

从 V3 目录运行；输入文件放在仓库外，路径示例中的 CACHE 请替换。下面不调用研究组的求解实现，不会发布来源行情。原始未修正的污染检验不默认从公开项目重放：其汇总对照在隔离缓存生成，不随仓库发布；如需重放，先用 `dea/assemble.py`（不加 `--unit-normalized`）生成私有输入，再用 `dea/study.py` 保存四份 `{group}_{anchor}_raw_contamination_aggregate.json` 至临时目录，最后将该目录传给 `audit/fund_compare.py --kind raw_contamination --results`。

```sh
OPENBLAS_NUM_THREADS=1 python -B audit/external.py --input CACHE/indices_price.csv --results trend/results
OPENBLAS_NUM_THREADS=1 python -B audit/fund_compare.py --input CACHE/funds_price.csv --results dea --kind unit_normalized
```

- 从提供者实际响应与原始指数档案逐项核对了 **9,704 个 A 股基金与基准收盘值**，从 FRED 响应逐项核对 **4,524 个美国指数收盘值**；核验使用日期和原始字段，不把 SHA 相同当作两家独立报价交叉验证。
- 用直接窗口求和、SVD 和显式圆形抽样重算美国 **48 行**（18 行多尺度、18 行区块重抽、12 行样本矩修复），最大偏差约 $4.1\times 10^{-13}$。后段日频到 21 日的 $\Psi,Q$ 分别变动 +1.13、+2.13 个百分点，两组名义重抽带都跨零。12 个配对中有 10 个的样本矩若要满足 Loewner 单调性需正的算子范数修复；这是**必要下界**，没有联合采样区间便不是模型拒绝，零下界也不等于联合可行。区块带不保证近重根、断点、稀少的年度窗口下覆盖。
- 两套基金价格口径（原始污染对照、份额单位修正）各核验 **828 个几何数值、2,296 个前瞻式历史基准数值**，合计 6,248 项；份额单位修正口径最大偏差约 $3.8\times10^{-11}$。另跑 888 个独立径向小 LP，与解析两同行半径最大偏差约 $1.4\times10^{-16}$。小数精度是数值一致程度，不是逐基金的统计精度。

## 份额变动：两处不能当作收益

| ETF | 官方份额事件 | 未修正口径的影响 |
| --- | --- | --- |
| 易方达沪深300ETF 510310 | [上交所载发行人合并结果](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-09-23/510310_20240923_G18B.pdf)：2024-09-20 日终合并，9/23 新单位收盘，比例 0.49977589 | 原始收盘约翻倍；换算份额后该机械跳变消失。 |
| 南方中证500ETF 510500 | [发行人实施公告](https://www.nffund.com/DownLoader.java?filePath=%252Fmain%252Ffiles%252F2022%252F08%252F22%252F513929807319.pdf&utf8=1)及[发行人结果公告镜像](https://pdf.dfcfw.com/pdf/H2_AN202208291577764682_1.pdf)：2022-08-26 日终拆分，8/29 新单位收盘，比例 1.14539 | 原始收盘出现明显的表观下跌；换算份额后该机械跳变消失。 |

审查发现第二项不会触发原来的 20% 单日价格门槛。份额单位修正只按公告比例跨事件换算，不能用大幅波动阈值代替公告核查，也不校正现金分红、折溢价、费用或滑点。对其余四只的历史事件登记和异常价差未检出同时间窗内另一项份额拆合，不把这当作对所有企业行动的穷尽担保。原始污染输出供证伪对照，不作金融意义解释。

## 两同行几何独立推导

令两同行相对暴露为 $(a_t,b_t)$，$c_t=a_t-b_t$。非零斜率时中心权重唯一，$x_t=-b_t/c_t$；含全部三期的预算约束是 $\sum_{t>1}|x_t-x_{t-1}|\le B$。若任一期没有可行中心，半径记为缺失而不是零。零斜率且零偏移的日期可自由选权重，中心可行性只需检查相邻有固定权重日期之间的最小总变化；正半径仍不可能。

非零斜率的每个暴露角对应权重 $x_t\pm r/c_t$。对所有角都可行，等价于盒边界可行且对每个 $s\in\{-1,1\}^{T-1}$，$s^\top\Delta x+r\sum_t| (\Delta^\top s)_t/c_t|\le B$。脚本用它重算，不调用报告所用的原 LP 或动态规划。因此 **两同行、三日期、$B=0$ 时正半径的失败由维度决定**；即使 $B>0$，只要精确解存在且斜率非零，预算变化仅改变可行性，不能改变唯一精确权重给出的同一分数。

份额修正后，后段 $B=.5$ 的精确可行是 **4/21（沪深300组）、5/21（中证500组）**，但两个拟合窗都可行的合计是 **0/42**，换 50:50 共同基准也是如此。这里是载荷估计的窗口敏感性，不是基金总体概率，也不是对潜在载荷误差的置信区间。前瞻式历史基准按过去 126 日选权重，在训练结束后的时间段计分；精确版按各自指数后段覆盖 21/63 和 16/63 个基金×时间格。共同基准下变为 19/63 和 15/63，沪深300组上“精确匹配”的中位后验 beta 差还可比未约束基准大。不得把较小重叠子集上的结果外推到所有日期或经理。

## 数据来源与既有方法

- 2021 暖启动之前的两组实际跟踪标的经当期公告核验：[510300](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-04-19/510300_20200420_1.pdf)、[510310 的目标基金 §2.1.1/2.2.1](https://static.cninfo.com.cn/finalpage/2020-08-28/1208318322.PDF)（不是联接基金自身的 95/5 基准）、[510330](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-04-21/510330_20200422_1.pdf)、[510500](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-10-19/510500_20201019_7.pdf)、[510510](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-04-20/510510_20200421_1.pdf)、[512500](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-08-28/512500_20200829_1.pdf)。命名存续样本不构成期初所有产品的无幸存者偏差总体。
- [东方财富法律声明](https://about.eastmoney.com/home/legal)、[上证所信息网络授权声明](https://www.sseinfo.com/aboutus/authstatement/)及 FRED 的 [SP500](https://fred.stlouisfed.org/series/SP500)、[DJIA](https://fred.stlouisfed.org/series/DJIA)、[NASDAQCOM](https://fred.stlouisfed.org/series/NASDAQCOM)说明公开查询不等于再分发权限。只发布计算脚本、出处、校验指纹和汇总；重取供应商数据后须验证快照版本。FRED 这些是价格指数；30 成份的 DJIA 特别不能代表美国全市场。
- 前瞻式条件评价的最近基准：[Ferson–Schadt](https://doi.org/10.1111/j.1540-6261.1996.tb02690.x)。基准风险与退出偏差参见 [Roll](https://doi.org/10.1016/0304-405X(77)90009-5)、[Elton–Gruber–Blake](https://doi.org/10.1093/rfs/9.4.1097)。若另起美国公开基金持仓面板，可用 SEC [N-PORT](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets)和[明确的 EDGAR 内容复用说明](https://www.sec.gov/about/webmaster-frequently-asked-questions)，但要按实际披露时点而非基金报告期做连接，也不能把季度公开持仓当成逐日数据。

