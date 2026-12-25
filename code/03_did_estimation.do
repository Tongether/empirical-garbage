* ============================================================================
* 03_did_estimation.do
* 坐下来聊，还是拿了就走？——星巴克、瑞幸与中国城市创业质量（Stata 复现脚本 v2）
*
* 依赖包：csdid, drdid, eventstudyinteract, avar, reghdfe, ftools, ppmlhdfe
* 安装命令：
*   ssc install csdid, replace
*   ssc install drdid, replace
*   ssc install eventstudyinteract, replace
*   ssc install reghdfe, replace
*   ssc install ppmlhdfe, replace
* ============================================================================

clear all
set more off

* 1. 读取数据（请先完成 data/city_panel.dta 或由 city_panel.csv 导入）
import delimited "data/city_panel.csv", clear encoding("utf-8")

* 剔除北上广深
drop if is_bsgs == 1

* 生成面板 ID 与对数结果变量
encode city_id, gen(cid)
xtset cid year

gen ln_tech = ln(new_tech_firms + 1)
gen ln_all  = ln(new_all_firms + 1)

* 处理组 cohort 编码（never-treated 设为 0，符合 csdid 规范）
gen g_sb = cond(missing(entry_year_sb) | entry_year_sb > 2023, 0, entry_year_sb)
gen g_lk = cond(missing(entry_year_lk) | entry_year_lk > 2023, 0, entry_year_lk)

* 2. 主回归 A：Callaway & Sant'Anna (2021) —— 星巴克首店（notyet 对照 + 基期协变量）
preserve
    drop if g_sb > 0 & g_sb <= 2010   // 剔除样本期前已处理
    csdid ln_tech base_log_gdp_pc base_log_pop base_college_per10k, ///
        ivar(cid) time(year) gvar(g_sb) notyet method(dripw) cluster(cid)
    estat event, window(-4 5)
    csdid_plot, title("星巴克首店与科技类新注册企业（CS-DID）")
    graph export "outputs/figures/stata_csdid_starbucks.png", replace width(1800)
    estat simple
restore

* 3. 主回归 B：条件增量模型 —— 星巴克早已在场后，瑞幸首店进入效应
preserve
    keep if g_sb > 0 & g_sb <= 2015
    keep if g_lk == 0 | (g_lk - g_sb) >= 3
    csdid ln_tech base_log_gdp_pc base_log_pop base_college_per10k, ///
        ivar(cid) time(year) gvar(g_lk) notyet method(dripw) cluster(cid)
    estat event, window(-4 4)
    csdid_plot, title("瑞幸首店条件增量效应（星巴克已在场城市）")
    graph export "outputs/figures/stata_csdid_luckin_cond.png", replace width(1800)
    estat simple
restore

* 4. 分波检验：瑞幸 2018-2019 核心波 vs 2021-2022 联营下沉波
preserve
    keep if g_lk == 0 | inrange(g_lk, 2018, 2019)
    csdid ln_tech, ivar(cid) time(year) gvar(g_lk) notyet cluster(cid)
    estat event, window(-4 4)
restore

preserve
    keep if g_lk == 0 | inrange(g_lk, 2021, 2022)
    csdid ln_tech, ivar(cid) time(year) gvar(g_lk) notyet cluster(cid)
    estat event, window(-4 2)
restore

* 5. PPML 稳健性（处理三四线零值）
gen post_sb = (g_sb > 0 & year >= g_sb)
ppmlhdfe new_tech_firms post_sb if !(g_sb > 0 & g_sb <= 2010), ///
    absorb(cid year) vce(cluster cid)

* 6. 升级轨 B 模板：区县—年份面板 + 地级市×年份固定效应（若拿到分支机构注册数据）
* import delimited "data/county_panel.csv", clear encoding("utf-8")
* encode county_id, gen(did)
* encode city_id, gen(parent_cid)
* gen post_sb = (g_sb > 0 & year >= g_sb)
* reghdfe ln_tech post_sb, absorb(did parent_cid#year) vce(cluster parent_cid)
* ppmlhdfe new_tech_firms post_sb, absorb(did parent_cid#year) vce(cluster parent_cid)

* EOF
