# pairwise-json-schema-retry

## 领域

应用开发

## 主题

结构化输出校验与重试

## 说明

解析按代码块抽取、重试按提示加固、原文按可展开。

## 目录

- `ai/__init__.py`
- `ai/jsonparse.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_jsonparse.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
