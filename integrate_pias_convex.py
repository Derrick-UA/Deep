#!/usr/bin/env python3
"""
PIAS-Convex Integration Helper Script

自动将PIAS-Convex方法集成到PyRth Evaluation类
"""

import os
import sys
from pathlib import Path

def integrate_pias_convex():
    """集成PIAS-Convex到transient_scripts.py"""

    project_root = Path(__file__).parent
    scripts_file = project_root / "PyRth" / "transient_scripts.py"

    print("=" * 70)
    print("PIAS-Convex 自动集成工具")
    print("=" * 70)

    # 读取文件
    print(f"\n📖 正在读取: {scripts_file}")
    with open(scripts_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 检查是否已集成
    if 'pias_convex' in content:
        print("✅ PIAS-Convex 已集成!")
        return

    # 定位insertion point
    marker = 'if module.deconv_mode in ["lasso","elastic_net"]:'
    if marker not in content:
        print("❌ 错误: 无法找到marker行")
        print(f"   查找: {marker}")
        return

    # 准备插入的代码
    pias_code = '''if module.deconv_mode == "pias_convex":
            logger.info("Performing PIAS-Convex deconvolution for '%s'", module.label)
            module.z_fit_pias_convex()
            module.data_handlers.add("time_spec")
            logger.debug("PIAS-Convex deconvolution complete for '%s'", module.label)

        elif module.deconv_mode in ["lasso","elastic_net"]:'''

    # 替换
    new_content = content.replace(
        'if module.deconv_mode in ["lasso","elastic_net"]:',
        pias_code,
        1
    )

    # 备份
    backup_file = scripts_file.with_suffix('.py.bak')
    print(f"\n💾 创建备份: {backup_file}")
    with open(backup_file, 'w', encoding='utf-8') as f:
        f.write(content)

    # 写入修改
    print(f"✍️  写入修改: {scripts_file}")
    with open(scripts_file, 'w', encoding='utf-8') as f:
        f.write(new_content)

    print("\n" + "=" * 70)
    print("✅ 集成完成!")
    print("=" * 70)
    print("\n后续步骤:")
    print("1. 更新测试参数:")
    print('   "deconv_mode": "pias_convex"')
    print("\n2. 运行验证:")
    print("   pytest tests/cases/test_pias_convex_module.py -v")
    print("\n3. 如需恢复原始文件:")
    print(f"   cp {backup_file} {scripts_file}")
    print("\n" + "=" * 70)

if __name__ == "__main__":
    try:
        integrate_pias_convex()
    except Exception as e:
        print(f"❌ 错误: {e}", file=sys.stderr)
        sys.exit(1)
