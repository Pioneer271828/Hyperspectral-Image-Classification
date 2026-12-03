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

## WP02 原生分块小窗入口

输入由有权限的数据方或公开数据适配器提供。几何阶段使用单独的无标签清单和获准的本地小窗目录。命令将回执写到标准输出，适合在授权 LXC 上把数据、代码和接收证据分开核验。

```bash
python -m research.paper2_neon_emit.geometry_cli \
  --manifest /path/to/geometry-manifest.json --root /path/to/approved-chips
```

`schema_version: 1`，必填 `protocol_id`、`evidence_kind`、`quality_scope`、两项 `views` 与 `comparison`。按来源用 `public_observation`、`custody_release` 或 `controlled_fixture`。仅有 NoData 时用 `declared_nodata_only`，这种回执的诊断计数不通过正式 QA。只有经发布说明核对过的完整产品 QA 用 `provider_quality`，并在各视图的 `required_quality_layers` 登记适用的必需层。

- 每个视图绑定仪器、产品、原始场景、UTC 时次、交付网格 CRS/仿射/形状、`[row_off, col_off, height, width]`、原生有效波长与 FWHM 或其缺失。每个反射率、QA 或原像元索引 GeoTIFF 材料绑定根目录内相对路径、字节、SHA-256 和 1 基文件波段。反射率要求每波段缩放、偏移及 NoData，输出量纲为 1。QA 使用整数集合或位标志。根据多层 QA、数据集掩膜、NoData、非有限和无效原像元编号联合屏蔽。读取的是角色批准的本地资产，校验摘要会流式读完该资产，GDAL 只解码和小窗相交的块。不要把未批准的整景交给此入口。
- 已正射但有原阵列查找表的输入保留发布方导出的原始行列编号栅格，存为扁平 `native_ids` 及 `native_shape`。规则仿射裁片保留 `native_origin`。除 GeoTIFF（`format: "geotiff"`，默认）外，`native_window.py` 新增有界原生容器读取：`format: "neon_hdf5"` 直接读取 NEON AOP `DP3.30006.002` HDF5（校验文件头、硬链接/非虚拟数据集、内嵌 EPSG/WKT/`Map_Info`、整数量化缩放与 NoData、`Band_Window_{1,2}` 及末 10 波段屏蔽、逐像元 `Weather_Quality_Indicator`/`Data_Selection_Index`/`Acquisition_Date`）；`format: "emit_netcdf4"` 直接读取配对的 EMIT L2A V001 `RFL` + `MASK` NetCDF4（校验 `_NCProperties`、NetCDF4 维度标尺、`granule_id` 与 UTC 时刻、RFL/MASK 一致的 GLT、5 项像元标志及高位优先解包的 `band_mask`）。产品级时次不代替逐像元飞行线日期。
- `comparison.grid` 固定同一投影到米的北向网格。北向同 CRS 输入沿用精确轴分离交集；异 CRS 或旋转仿射输入由 `projected_overlap.py` 通过局部重投影加密边多边形（校验 4/8/16/32 自适应分段 Hausdorff 曲率与面积重叠容差）按相交面积筛覆盖范围和 QA，并携带原像元编号与代表中心误差。使用固定 `comparison.registration` 轴上的近邻好波段做梯度位移诊断。所有候选位移在相同支持上比较，不自动移动任何像元。共同格、完整奇数边长邻域、角色矩形内邻域和确定性中心 ID 去重各有分母。即使几何和 QA 预检都通过，中心像元及相同场景的邻域也不能当作独立地理单元。
- 光谱诊断按 007 原固定轴和 12 nm 最大相邻跨度报告精确对应、相邻波段插值范围和缺口。GeoTIFF 入口只看实际交付轴，原生 HDF5/NetCDF4 入口同时绑定内嵌全谱波长与好波段掩膜并在 `frozen_pair` 复核。固定几何回执和真实源角色、独立参考地块（准入规则见 [independent-reference-selection.md](independent-reference-selection.md)）及确认角色后，才用原 `adapter.py` 的源质心和双视图同点度量。几何回执不会开启标签或 query，也不提供模型分数。

验收命令在同一 LXC 运行。`python -m unittest research.paper2_neon_emit.test_geometry_intake research.paper2_neon_emit.test_frozen_pair research.paper2_neon_emit.test_native_custody -v` 独立生成带块的 GeoTIFF、原生 NEON HDF5/EMIT NetCDF4、跨 CRS/旋转重叠、托管签名与几何对抗夹具。`PYTHONPATH=research/paper2_neon_emit python -m unittest discover -s research/paper2_neon_emit -p test_adapter.py -v` 复验原科学基线。


## 封存后评分

此入口沿用 NIWO 方案的二分类语义与 C8 质心。类别 0 为林地，类别 1 为合并的灌丛或草本覆盖。NEON 是单独源站点的唯一拟合视图。两种目标观测须在指定地理单元、同一网格和同一中心上评分。

1. 先运行无标签几何入口，存其通过的产品 QA 和配准回执。拟合登记用 `target_manifest` 与 `target_geometry` 绑定小窗和几何摘要，用 `axes` 保存每个产品的完整原生波长、好波段掩膜与实际交付的零基原列。只交付足以覆盖固定轴的相邻列即可。评分入口重新核对完整轴上真正相邻的原列（对原生 HDF5/NetCDF4 同时强制与内嵌全谱一致），拒绝把裁片中恰好排列相邻的两列视为原生相邻。
2. `source` 绑定 `view`（支持 `geotiff` 或 `neon_hdf5`）、`grid`、`roles` 和独立授权的 `points`。不同源产品可另给 `axis`。源标签表只供拟合，含 `id, unit, row, col, truth`。冻结登记另给不包含真值的 `target_centres` 和 `bootstrap`（预先指定 draws 和 seed）。两个位置的米制采样尺度一致，且地理范围不相交。只使用整窗位于各自登记角色内、源像元去重且通过双侧质量标记的中心。NEON 用面积汇聚，EMIT 用有原索引证明的正射网格最近像元。源侧一次固定质心拟合，优化步数为 0。
3. `freeze` 在打开源拟合标签前重放目标几何与波段契约。输出封存后的模型、每个目标中心的两侧预测、拟合分母、摘要和零确认标签读取记录。若真实产品或地理角色缺失，评分阶段停止。两个步骤都须由调用者提供从原审批、封存记录取得的 SHA-256。程序校验文件身份并复核已有角色约束，签发方身份与标签独立性由项目托管流程核实。
4. 单独的确认签发记录必须绑定 `protocol_id`、`evidence_kind`、`prediction_sha256`、`target_geometry_sha256` 与独立 `authority`。它的 `confirmation` 只指向已获准的目标标签表，依封存顺序提供 `id, unit, truth`。文件引用使用根目录内的相对路径与 SHA-256。当 `evidence_kind == "custody_release"` 时，`custody.py` 在打开预测或确认表前强制校验操作方环境变量 `PAPER2_CUSTODY_REGISTRY`（必须指向提交目录外的独立信任登记文件）及 `--custody-signature` 提供的分离式 Ed25519 签名（签名消息为固定上下文前缀拼接 `release_sha256` 原字节）；`controlled_fixture` 拒绝接受托管签名。`score` 复核双侧预测完整性后才读确认表，输出 OA、AA、逐类分母、各侧正确数、同格改判、两侧独占正确、按单位效应及 `custody_registration`。按单位有放回重采样的区间仅描述观察到的单元，一单位不给区间。受控夹具的单元不计入真实独立确认。

```bash
python -m research.paper2_neon_emit.frozen_pair freeze \
  --root /approved --manifest /approved/evaluation.json --manifest-sha256 "$evaluation_sha" \
  --output /run/predictions.json
PAPER2_CUSTODY_REGISTRY=/operator/custody-registry.json \
python -m research.paper2_neon_emit.frozen_pair score \
  --root /approved --prediction /run/predictions.json --release /approved/confirmation-release.json \
  --release-sha256 "$release_sha" --custody-signature "$signature_hex" --output /run/scores.json
```

本合约沿用 TEAK → NIWO 的相互独立站点分工。Council 实测回执只能进入上面的几何流程。其它产品对采用不同语义、原尺度或源设备时，需要预先定下相应的评价合约和角色再接入。

