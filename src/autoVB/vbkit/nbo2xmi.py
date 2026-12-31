"""用内存中的分子数据和 NBO 系数生成单个 XMVB 输入。"""

from dataclasses import replace
from pathlib import Path

from ..active_space import ActiveSpaceResult, NBOData
from ..models import MolecularData, VBSettings, XMIPassthrough, autoVBInputData


def generate_xmi(
    molecule: MolecularData,
    data: NBOData,
    *,
    basis: str,
    settings: VBSettings | None = None,
    selection: ActiveSpaceResult | None = None,
    method: str = "vbscf",
    name: str = "molecule",
    ao_order: str = "gaussian",
    passthrough: XMIPassthrough | None = None,
    output: str | Path | None = None,
) -> str:
    """返回 XMI 文本。仅在指定 output 时将同一文本写入该路径。

    系数矩阵每行对应 data.orbitals 中的一项，每列对应一个 AO。
    ao_order 指明笛卡尔 D/F 分量顺序，可选 gaussian、gamess 或 xmvb。
    selection 可复用 select_active_space 的结果，编号从 1 开始。
    默认按 AOA 排序，未提供 AOA 时采用 Rumer 排序。
    此接口只生成输入，不运行 Gaussian、GVB 或 XMVB 前置计算。
    """
    from ..io.writers import format_xmi
    from ..nbo.nbo import XMVBNBO

    options = replace(settings) if settings is not None else VBSettings()
    if options.guess not in ("nbo", "pnbo") or options.orb.lower() == "oeo":
        raise ValueError("For a single XMI use guess=nbo or pnbo and orb=hao, mixed or oeo_direct.")
    if options.draw_rumer:
        raise ValueError("generate_xmi does not write a Rumer graph. Set draw_rumer=False.")
    if options.nbo_file is not None:
        raise ValueError("Pass NBOData without nbo_file for in-memory generation.")
    if selection is not None:
        if method.lower() == "blw":
            raise ValueError("BLW uses all occupied orbitals and does not accept a selection.")
        if not selection.aoi or options.aoa or options.aoa_bond or options.aoi:
            raise ValueError("Provide a nonempty selection without additional AOA or AOI settings.")
        if (options.nae or options.nao) and (options.nae, options.nao) != (selection.nae, selection.nao):
            raise ValueError("Requested active space size conflicts with selection.")
        options.aoi = list(selection.aoi)
        options.nae, options.nao = selection.nae, selection.nao
    options.validate()
    params = autoVBInputData(
        title=name, filename=name, filepath=Path(name), basis=basis, method=method,
        geometry=molecule.to_xyz(), charge=molecule.charge, spin=molecule.spin + 1,
        vbsettings=options,
    )
    model = XMVBNBO(name, molecule, params, nbo_data=data, ao_order=ao_order)
    if method.lower() != "blw":
        _, _, rows = model.get_aoi(auto_set=True)
        model.split_inactive_active_orbitals(rows)
        if selection is not None:
            centers = [atom for bond in model.active_orb_atom for atom in bond]
            if centers != selection.active_atoms:
                raise ValueError("The selected NBO connections do not match selection.active_atoms.")
    text = format_xmi(model.get_xmidata(), passthrough)
    if output is not None:
        Path(output).write_text(text, encoding="utf-8")
    return text
