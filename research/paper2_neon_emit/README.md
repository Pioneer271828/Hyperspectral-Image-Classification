# 论文二独立数据准备 · NIWO/TEAK 的 NEON–EMIT 配对

**当前结论：原始产品和跨地候选已核实，项目确认仍待放行。** 005 的 C17/C18 用的是徐州与洪湖的开发点。按 C9/Issue 529 和 C10 已有覆盖查重，HyRANK 原始标注几何/类别对应与 SpectralEarth 数据访问仍有缺口。WHU 同家族对照、Houston 同系列和 FLAIR 多光谱的既有定位保留。此次补充美国 NEON NIS 与 ISS EMIT 两个真实不同设备家族，并把其中一个同地点双观测用作产品比较。该候选使用新的粗地表覆盖任务。

## 原始依据与产品身份

- **待确认点 NIWO（科罗拉多）**。NASA VITALS 用 EMIT granule `EMIT_L2A_RFL_001_20230625T170814_2317611_005` 与 2023 NIWO 的 NEON 产品示范实测重叠。LXC 直接查询 CMR 得 HTTP 200，固定 `G2736967625-LPCLOUD`。其场景云量为 8%，实际交集有效 QA 待核。NASA 列出三次 NEON 飞行日期 7 月 24 日、8 月 15 日和 8 月 21 日，比该 EMIT 观测晚 29、51、57 日。示范绑定 NEON 产品系列及 tile 名 `NEON_D13_NIWO_DP3_454000_4431000_bidirectional_reflectance.h5`，项目尚缺该 tile 的正式版本、像素飞行线日期和实际几何回执。 [NASA 观测搜索](https://nasa.github.io/VITALS/python/emit_neon/01_Finding_Co-located_NEON_EMIT_Data_NIWO.html) · [NASA 产品示例](https://nasa.github.io/VITALS/python/emit_neon/02_Exploring_NEON_and_EMIT_Reflectance_Data_NIWO.html)
- **拟合点 TEAK（加州）**。NEON 公共产品 API 列出 TEAK 的 2023-07 和 NIWO 的 2023-08。对 TEAK 站点 WGS84 中心查 CMR，2023-05 至 10 月前有 5 条相交记录。7 月 31 日的 `G2743397410-LPCLOUD` 场景云量 5%，仅作为未来同地复验线索。站点中心命中只是目录条件。拟合只使用 TEAK 的 NEON，两个地点的 2023 年 tile 明细接口均返回 403。现行 NEON 政策为 CC BY 4.0，完整文件取得使用受权账号。 [TEAK 官方站点](https://www.neonscience.org/field-sites/teak) · [NIWO 官方站点](https://www.neonscience.org/field-sites/niwo) · [NEON 数据使用政策](https://www.neonscience.org/usage-policies)
- **共同观测**。NEON DP3.30006.002 是含 BRDF/地形订正的机载 NIS（JPL AVIRIS-NG）1 m 地表反射率产品，含 426 个波段。EMIT V001 的 ISS 产品原数组为未正射的 285 波段地表反射率，标称 60 m、381–2493 nm，原生 GLT、波段中心/FWHM 与 QA 提供在产品文件中。NASA 产品页说明 EOSDIS 开放使用，下载流程需 Earthdata 账号。准确的入选列、掩膜及单位均须绑定到实际成员。 [NEON 产品](https://data.neonscience.org/data-products/DP3.30006.002) · [EMIT 原始发布](https://doi.org/10.5067/EMIT/EMITL2ARFL.001) · [EMIT 产品指南](https://lpdaac.usgs.gov/documents/1569/EMITL2ARFL_User_Guide_v1.pdf)
- **共同标签**。拟定 USGS Annual NLCD 2023 的 41/42/43 合为森林，52/71 合为灌丛或草本覆盖，其他类及未释义区域排除。目录的主导地类给出候选语义线索。TEAK 拟用 USGS 公共地类图作为训练参考，NIWO 由托管方在同一 60 m 评价单元上提供独立参考。优先先用原 USGS CC0 参考产品的空间坐标做私下覆盖普查并回传聚合计数。该产品全美共有 8,360 个 30 m 解释样地，单个参考样地不足以确认完整 60 m 足迹。若支持不足，使用经项目授权的独立图像解释多边形覆盖完整足迹，并保留标注来源、年份、解释者与复核批次。 [USGS 类别及使用说明](https://www.usgs.gov/centers/eros/science/annual-nlcd-land-cover-classification) · [USGS 独立参考发布](https://doi.org/10.5066/P13EDMAF)

## 放行后的执行路径

1. 托管方先提供正式版本与文件清单，通过 NEON 门户取得 TEAK 与 NIWO 的 2023 .002 产品清单，通过 CMR/LP DAAC 绑定上述反射率和配套掩膜。确认实际飞行线日期、视角、足迹及有效交集。初步几何与格式接入仅需每地一个合法小窗口，按原产品字节或授权裁剪服务确定下载量再登记。保持标签和模型侧物理路径分离，先冻结无标签几何名单及 QA，禁止按模型分数补点。
2. 沿 NASA VITALS 的 GLT 路径正射 EMIT，以 EPSG:5070 的 60 m 网格固定评价坐标和角点。对同格内 NEON 面积加权汇聚，对 EMIT 从已正射源格按最近像元映射，保留一个原始 EMIT 像元只贡献一个候选中心并回查邻域有效性。记录投影参数、工具版本、原生中心误差与面积支持。两视图共同排除无效、积雪或受云/影遮挡的格子和模糊标签，并保持两边 7×7 上下文完整、位于登记角色内。空间单元应来自可解释的地块/多边形或在数据前固定的独立站点块，所有相交或共享窗口的单元合并。若无法给出独立单位数量，报告支持量和限制。
3. 从产品元数据获取全波长及可用列。使用预先给出的 450–1000 nm、25 nm 间隔共同轴，线性插值要求相邻原生有效列且间距 ≤12 nm。NEON 缩放按成员元数据，EMIT 用已解码反射率。提交者冻结产品、波段索引、成员配对、地理组、格子清单和角色掩膜摘要。该对齐属于中心波长数值对应，仍存在各产品带宽和光谱响应差异。
4. 用 `adapter.py` 从外部已配准数组提取完整角色窗，复用 C8 描述符与固定质心。仅在 TEAK NEON 的获准拟合标签做一次 CPU 质心计算，预算 0 优化更新、0 超参数搜索、0 目标拟合或校准。一个冻结模型对 NIWO 两种设备输入分别预测。两边使用同一目标坐标、同一结果顺序。冻结模型和两份预测后，由托管评分侧消费授权参考。若另议复验 C18 的归一化机制，需要新的独立拟合统计和相应对照预算。
5. 主报告为每地理单元先计算 EMIT−NEON 的 OA 差，再对已登记单元等权平均。附各产品 OA 和类召回、像元加权差值、两类分母、同一像元两臂正误转换、NLL 差和地理单元内差值。NLL 来自固定质心的概率变换，属于描述量。任何单位被排除，应在查看预测前由双方 QA 与角色规则决定。缺少有效配对或两类支持时停在未能评测。

两处拟议地点在不同州。目标侧目前候选为 1 个 NIWO 同地站点，项目已准入独立采集对、独立地理单元和目标确认格均为 **0**，真正可用的各类支持为 **未知**。美国候选没有复用 005 的徐州/洪湖观察。公开参考的 8,360 是全美分母。NIWO 同地配对抑制地点差异，日期、照明/视角、分辨率、混合像元和辐射处理仍随产品变化；单次有效采集对的结果只描述该站点和采集组合。未来 TEAK 作为独立复验需再预留其他拟合地点。

`freeze.template.json` 是待补授权、产品和角色证据的冻结清单。`catalog_sources.json` 记录原始资料、目录请求与实际 HTTP 回执。外部 NASA 源码用于识别官方 GLT 路径，包内复用项目 C8 模型与度量，真实 geospatial 入库环节仍待以固定产品验证。本包的可执行测试用合成数组，从固定网格/掩膜、波段、类别、质心到双视图配对，真实拟合和确认标签读取均为 0。

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s research/paper2_neon_emit -p 'test_adapter.py' -v
python research/paper2_neon_emit/check_catalog.py <public-json-directory>
```
