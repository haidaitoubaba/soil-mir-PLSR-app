# Soil MIR PLSR App 下一版本开发计划

**状态**　已确认开发。开发基线为 `29000ed`，旧版功能对照为 v0.5.0（`2654629`）。本轮验收采用 [Claude 审核后的逐项决定](../NSSH_matched_validation/下一版本计划_Claude审核与复核.md)。

**目标**　让用户能指定 QC 输出和单次导出的位置，能从 Results 准确打开刚重拟合的模型，并在同一套 General A 搜索中重新使用 v0.5.0 的全部 11 种预处理。

**实现方式**　沿用现有 Streamlit 页面、桌面文件选择器、模型目录和 Python 数值引擎。先交付目录选择与模型交接，再逐项验证新增预处理。OPUS 8.7.10 用于生成对照，日常训练和预测由 App 独立完成。

**依据**　本轮对 `29000ed` 的使用反馈、v0.5.0 与 `29000ed` 的源码对照，以及已确认的 [v2.1 建模方案](../NSSH_matched_validation/PLSR_App_QUANT2_统一建模最终修改方案_v2.1_待确认.md) 和 [NSSH 验收报告](../NSSH_matched_validation/PLSR_App_v2.1_NSSH_OPUS_验收报告.md)。两份报告位于本机 NSSH 工作区。

> 执行者可按下列复选项分项开发和验收。使用 Codex 开发技能时，可按 `superpowers:executing-plans` 执行，或将独立任务交给 `superpowers:subagent-driven-development`。

## 共同约束

- 新建模型、外层每轮训练和最终部署模型共用 General A。保留 K-fold、Monte Carlo、LOSO、LOGO、Kennard–Stone 五种 validation 各自的外层土样划分，以及同一土样重复扫描同进同出的规则。
- 新配置继续默认勾选现有四种一阶导数候选。平滑点数预填 17，可选 5、9、13、17、21、25。max rank 预填 15，可设 1–50。读取历史方法时使用其保存参数。Kennard–Stone 用来选样的窗口仍由其独立设置控制。
- 复现 OPUS 时，两边使用相同的校准谱来源、逐谱参考值、样本角色、内折及评分尺度。App 自动估计 Box–Cox、Yeo–Johnson 的 λ 时，继续在每个内折训练子集估计，逐谱逆变换后按土样在原单位评分。
- 保留旧项目的配置、模型和运行产物。旧 `.joblib` 按保存时的预处理和系数预测。增加候选是用户可选的操作，旧配置迁移时逐项显示保留的方法和需要用户处理的选项。

**优先验收的五种情况**

1. 从数据源 A 切换到 B，自动目录随之调整，手动指定的目录按选择保留。
2. 单次导出另选文件夹，其他 QC 产物仍写入其总目录。
3. 同一属性保存多份重拟合模型，每个入口均选中对应文件。
4. 只选原始谱或 SNV，训练只执行一次有效搜索。
5. 读取旧模型和旧配置，可以还原其处理方法和实际预测结果。

## 第一阶段　修复日常操作

| 顺序 | 用户操作 | 完成标准 |
|---|---|---|
| 1 | 在 QC Setup 选择输出目录 | 可以浏览或手输。自动路径跟随光谱源，手动路径由用户控制。 |
| 2 | 按审核决定导出光谱 | 原按钮仍可一键导出，也可只为这次导出另选父目录。 |
| 3 | 在 Results 调整 rank 后预测 | 能直接选中刚保存的重拟合模型，并在 Predict 核对身份。 |
| 4 | 打开 OPUS 档案或冻结 QC 清单 | 方法文件、采集目录和清单都可以浏览选择。使用冻结清单仍需明确选择。 |

### 1. QC 输出目录与单次导出

主要文件为 [Spectral QC 页面](app/pages/1_Spectral_QC.py)、[QC 会话状态](src/soil_mir/ui_qc_source.py)、[原生路径选择器](src/soil_mir/services/local_paths.py) 和 [光谱导出服务](src/soil_mir/services/qc_manifest.py)。

- [ ] 在 **Setup → QC output directory** 增加 `Browse…`，保留文本输入并提供“恢复默认”。默认值取当前光谱源的上一级目录下的 `Spectral_QC`。会话里分别记录路径和来源。用户浏览或手输即视为手动指定，恢复默认后才重新跟随光谱源。
- [ ] 在 **Export spectra by review decision** 的导出按钮旁显示目标父目录，增加 `Browse…` 和“使用 QC 默认目录”。不改选时，仍直接导出到 `<QC 输出目录>/QC_Spectra_<时间戳>/`。改选时，在所选父目录下创建同样的独立子目录。选择文件夹本身不触发复制。
- [ ] 把一次性目录与 QC 总目录分开保存。导出成功后显示实际目录，并让“打开导出文件夹”指向该次成功结果。成功或切换批次后清除一次性选择，失败时保留选择供重试。Excel 报告、审核快照和冻结清单继续跟随 QC 总目录。改变输出位置无需重跑 QC。
- [ ] 用不同父目录下的 A、B 两批光谱验收。分别覆盖自动跟随、手动指定、恢复默认、取消浏览，以及两次连续导出。选 `Rescan required` 时核对预览数量、导出清单与实际扫描 ID。保留现有源目录保护和独立子目录规则，核对审核决定与输入文件均未被改写。[QC 数据源测试](tests/test_rc7_qc_source.py) · [导出与清单测试](tests/test_qc_manifest.py)

### 2. Results 把正确的模型交给 Predict

主要文件为 [Results](app/pages/4_Results.py)、[模型目录](src/soil_mir/services/model_catalog.py)、[重拟合服务](src/soil_mir/services/refit.py) 和 [Predict](app/pages/5_Predict.py)。

- [ ] 重拟合成功后，就地显示属性、预处理、实际保存 rank 和模型文件，增加 `Use this refit in Predict`。保留原最终模型的预测入口，并用按钮文字区分两份模型。
- [ ] 按保存结果返回的具体模型路径和模型目录记录交接，保留 `final_only_refit` 身份。Predict 显示实际载入的模型及 rank。外层验证指标注明来自原运行。若要评价手动调整后的模型，应对该模型单独验证。
- [ ] 对同一属性连续保存两份不同 rank 的重拟合。从各自入口预测同一条盲谱，与手动浏览选择对应 `.joblib` 的结果逐一核对。再切换属性、打开原最终模型，检查模型身份和路径。[模型目录测试](tests/test_model_catalog.py) · [预测入口测试](tests/test_prediction_helpers.py)

### 3. 档案和冻结清单的文件选择

- [ ] 在 [Modeling Data 的档案入口](src/soil_mir/ui_archive.py) 给 `.q2` 方法文件和可选原始采集文件夹增加 Browse。选取 `.q2` 后延用同目录配套 `.q2v` 和可选 `.q2o` 的识别。原始采集目录留空时显示“使用方法内嵌光谱”，选定后显示实际来源。浏览或取消应保留已填写的表单参数。
- [ ] 在 [Run → Preflight](app/pages/3_Run.py) 给冻结 QC 清单增加 JSON 文件选择器。同一数据源已有冻结清单时，再提供 `Use current frozen selection`。只有用户选用才应用，并继续校验冻结状态、数据源与文件身份。恢复未完成运行时沿用该运行已记录的清单。
- [ ] Windows 和 macOS 各实测一次文件浏览、目录浏览、取消和手输路径。覆盖含空格或中文的目录、未冻结清单及其他批次的清单，核对错误提示和最终使用的来源。[路径选择测试](tests/test_local_paths.py) · [档案测试](tests/test_quant2_archive_service.py) · [Preflight 测试](tests/test_preflight.py)

## 第二阶段　恢复五种预处理

v0.5.0 的训练菜单有 11 项。`29000ed` 接入 General A 时把训练配置限定为当时已接通的 6 项，因此菜单中少了 5 项。现有六项为一阶导数、一阶导数 + SLS、一阶导数 + SNV、一阶导数 + MSC、SNV 和原始谱。以下五项需接通 **Configuration → Run → Results 重拟合 → 保存 → Predict**。旧版函数仍在 QC 预览里可用，正式建模要单独核对处理顺序和模型重载后的数值。

| 恢复项目 | 开发决定 | 对照依据 |
|---|---|---|
| `MSC` | 在未求导的光谱上做独立 MSC。核对分段方式和校准参考谱，随模型保存参考谱用于盲预测。 | 本机 Bruker《QUANT》手册图 10.44 的 Optimize 设置列有此项。用原生单方法搜索和逐谱预测验收。 |
| `2nd Derivative` | 显式实现二阶导数。用原生结果确定系数、方向与单位、窗口、边缘通道策略，以及求导和截取波段的顺序。 | 同为手册明确列出的候选。重点检查全谱两端和不连续选区边界。 |
| `SG Smoothing` | 表示零阶 SG 平滑，保留吸光度尺度。与“计算导数时的平滑点数”分别显示。 | 先核对本机 Optimize 能否独立选择和导出该候选。 |
| `2nd Deriv + SNV` | 先做二阶导数，再按选区执行 SNV。保存两步的顺序与归一化规则。 | 核对原生组合。若作为 App 扩展，以已验二阶导数和拼接选区上的 SNV 独立复算。 |
| `2nd Deriv + MSC` | 先做二阶导数，再做 MSC。保存选区及校准参考谱，预测时复用。 | 核对原生组合。若作为 App 扩展，以已验二阶导数和分段 MSC 独立复算。 |

**建议的归类规则**　前两项按 OPUS 原生方法开发，完成数值验收后开放。后三项若有完全相同的原生候选，执行同一套验收。若确认无对应项，作为明确标注的 **App 扩展预处理** 开放，仍使用 General A 选择波段与 rank。原生对应关系尚未查明时，在方法支持表中注明“待核实”。单独 SG 作为扩展时，建议在完整工作网格上做二阶多项式、零阶 SG 平滑（端点使用局部多项式插值），再截取选区。已有原生对应但数值未通过的项目，标为“原生对照未通过”，保留首个差异和输入记录供复核。仅开放已通过相应验收的项目。

### 4. 统一训练、重拟合与预测的预处理配方

- [ ] 用一份方法定义驱动菜单和数值分支，明确每种方法是否使用窗口、导数阶数、后处理和来源。当前代码中的 `method >= 7` 会把二阶导数带入一阶导数路径，`method == 11` 仅处理一阶导数 + MSC。这两类分支要同时检查训练、档案重建和预测。[配置校验](src/soil_mir/general_a_settings.py) · [数值引擎](src/soil_mir/quant2.py) · [预测与序列化](src/soil_mir/quant2_prediction.py)
- [ ] 将新方法接入原始采集谱与档案内嵌谱两条路径、手动重拟合和独立 Predict。模型记录实际配方、网格、窗口、选区、MSC 参考和保存 rank。旧版标识继续可读，候选缓存包含足以区分新旧处理实现的版本信息。[光谱准备](src/soil_mir/io/quant2_spectra.py) · [训练与模型包](src/soil_mir/quant2_training.py) · [档案服务](src/soil_mir/services/quant2_archive.py)
- [ ] 在 [Configuration](app/pages/2_Configuration.py) 同页展示原生已验候选与 App 扩展，旧配置载入时列明映射结果。只选原始谱、SNV 或单独 MSC 时，窗口显示“不适用”，只搜索一次。混合选项中有方法使用窗口时，每个点数仍用同一训练集、同一内折比较，并保留可核查的候选顺序。
- [ ] 在 [QC 预览](src/soil_mir/services/spectral_qc.py) 与其界面注明，显示用导数按采样点计算，MSC 参考来自当前土样的对齐重复谱。切换预览不改变 QC 分类或审核决定。用相同光谱分别检查显示标签、保存配方和实际预测。[预处理训练测试](tests/test_quant2_training.py) · [QC 批次测试](tests/test_spectral_qc_batch.py)

## 第三阶段　数值验收与交付

用非 NSSH 合成光谱确定处理规则，锁定实现后再打开 NSSH 验收结果。如果需要用 NSSH 调整算法，按两个指标共用的物理土样 ID 重新隔离开发集与盲验集。保留相同来源的逐谱方法尺度参考值和原生二进制结果，核实优化赢家、Validate 推荐和实际保存的配方、rank 及文件 SHA-256。单方法和原生混合搜索均需核对。扩展方法按独立算法验收，在菜单和报告标明来源。同分结果按原生选择核查，离散选择有差异的项目暂缓通过。

| 验收对象 | 固定输入及合格标准 |
|---|---|
| 现有四个默认候选 | 使用 v2.1 留存的 pH 603 个土样、TC 687 个土样、原五个外折和各自十个内折，固定 17 点与 max rank 15。同源对照须复现 1,188 项的顺序、实际波段、推荐 rank、每轮删窗和赢家。十个赢家的 150 个 rank 点继续满足原容差。[既有候选对照](../NSSH_matched_validation/v21_acceptance/paired_audit.csv) |
| 新增原生方法 | 在 pH、TC 各自第一份冻结外折的校准集上，先逐方法单独 Optimize，再与现有候选混合搜索。交叉验证对照 RMSECV。另用历史固定测试名单和各档案自身的参考值对照 RMSEP，历史碳档案使用 `sq_TOC`，配对五折使用工作簿 `TC` 列。保存原生 `.q2o`、代表性全范围／删窗／赢家的 `.q2v` 和盲谱结果。候选顺序、通道、推荐 rank、接受路径及赢家逐项相同。方法尺度上 RMSECV／RMSEP 差 ≤ 10⁻⁶，R² 差 ≤ 0.001 个百分点，逐谱预测差 ≤ 5×10⁻⁶。 |
| App 扩展方法 | 对无原生对应的项目，用独立计算核对处理后光谱、每个 rank 的 PRESS、所选波段与最终预测。覆盖已知多项式光谱、分段选区、重复扫描和模型重载。报告注明比较对象及实际差值。 |
| 对新土样的表现 | 用相同的 pH、TC 外层五折，对比“原四项”和“加入新候选”两种搜索。只在外层训练集内选处理和 rank。对留出原始谱逐谱逆变换后按土样平均，以 pH 单位、TC 质量百分数的百分点报告 RMSE、MAE、R² 和 Bias，并写明 Bias 方向。扩大候选集后的赢家和外测变化照实记录。 |
| 外层划分与响应变换 | 用 v2.1 留存的设置回放五种 validation，逐组比较训练／测试土样 ID 和扫描顺序。对自动估计 λ 的两种变换，按冻结内折复算 λ 并在原单位按土样评分。[外层名单对照](../NSSH_matched_validation/v21_acceptance/outer_roster_audit.csv) · [旧版逐折 λ](../NSSH_matched_validation/v21_app_validation/lambda_v050_replay.csv) |
| 保存兼容性 | 重放已有 4,631 条同源 OPUS 盲谱记录并核对原容差。v0.5.0 的历史模型复测原来 1,092 条留出谱，原单位差 ≤ 10⁻⁸。新配方分别保存、重启和通过 Predict 盲测，核对保存前后逐文件结果。[盲测基线](../NSSH_matched_validation/v21_acceptance/live_opus_blind_audit.csv) |

- [ ] 在仓库根目录运行两组定向检查。路径与模型交接使用 `python -m pytest -q tests/test_rc7_qc_source.py tests/test_qc_manifest.py tests/test_model_catalog.py tests/test_prediction_helpers.py`，数值流程使用 `python -m pytest -q tests/test_quant2.py tests/test_quant2_training.py tests/test_quant2_archive_service.py`。将新增行为用例放在相应测试组。
- [ ] 定向检查通过后运行仓库完整测试 `python -m pytest -q`。Windows 上既有两项 macOS 解压权限测试的基线已记录，macOS 包另在真实 Mac 上解压并启动验证。
- [ ] 从同一提交构建 Windows ZIP 和 macOS TAR.GZ，记录版本、提交及 SHA-256。分别从解压后的 App 完成“选路径 → 导出”和“重拟合 → 盲预测”。
- [ ] 交付两个平台的发行包、方法支持表及一份 NSSH 对照报告。报告分别列出原生通过项、App 扩展、首个未解释差异和外测指标，便于用户决定实际训练时勾选哪些方法。
