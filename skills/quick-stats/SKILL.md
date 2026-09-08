---
name: quick-stats
description: 统计一组整数的个数、总和、最小值、最大值和平均值，也用于测试 Skill 激活及 Python 脚本资源读取。
---

# 简单数字统计

1. 提取用户提供的整数；只有用户要求使用示例数据时，才使用 `10 20 30`。没有数字时请用户补充。支持 1–100 个整数，每个数的绝对值不超过 1,000,000,000。
2. 使用 `read_skill_resource` 读取本包的脚本：

   ```json
   {"skill_name":"quick-stats","path":"scripts/summarize.py","offset":0,"max_chars":4000}
   ```

3. 按脚本中的规则给出 `count`、`sum`、`min`、`max`、`mean`，平均值保留最多 6 位小数。资源读取失败时说明错误，不声称已读取脚本。
4. 当前项目的 Skill 工具只读取源码，不执行 Python。回答注明“根据脚本逻辑推导，未执行脚本”；不要把读到源码说成已经运行成功。

## 手动验证脚本

在项目根目录运行：

```powershell
python skills/quick-stats/scripts/summarize.py 10 20 30
```

预期输出：

```json
{"count": 3, "sum": 60, "min": 10, "max": 30, "mean": 20.0}
```

脚本只使用 Python 标准库，将结果写到标准输出，不读写文件、不访问网络。非法输入返回非零退出码。

聊天测试示例：`$quick-stats 请读取附带脚本，统计 -5、0、5，并说明是否实际执行了脚本。`
