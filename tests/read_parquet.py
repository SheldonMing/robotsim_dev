import pyarrow.parquet as pq

table = pq.read_table("assets/test_data/meta/tasks.parquet")

# 转成 Python 字典
data = table.to_pydict()

print(data.keys())
print(len(data[list(data.keys())[0]]))   # 行数
print(data[list(data.keys())[1]])        # 第一列数据