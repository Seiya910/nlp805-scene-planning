# Run

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.5 scipy==1.18.1 spacy==3.8.7 click==8.1.8 typer==0.15.4

# 布局顺序检查 / layout-order check
.venv/bin/python -m semantic_analysis.run

# ◇ 换成解析器目录或已安装的包名 / local parser path or installed package
.venv/bin/python -m semantic_analysis.run --parser '◇'

# ◆ 换成可选的提示词文件 / optional file with one prompt per line
.venv/bin/python -m semantic_analysis.run --parser '◇' --prompts '◆'
```
