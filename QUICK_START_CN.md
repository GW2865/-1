# 快速部署（给同事看的）

## 1）本地运行
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

## 2）生成可分享网址（推荐：Streamlit Cloud）
1. 把整个文件夹上传到 GitHub（新建仓库后直接拖拽也行）
2. 打开 Streamlit Community Cloud，新建 App
3. 入口文件选择：`app_streamlit.py`
4. Deploy 完成后会得到一个网址，复制分享即可
