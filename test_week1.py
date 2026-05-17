# test_week1.py
import sys

from survey_agent.tools.web_tools import read_webpage, search_web
from survey_agent.tools.rag_tools import RAGManager

def is_fetch_error(content: str) -> bool:
    """判断 read_webpage 返回的是否为错误文本。"""
    return content.startswith("读取网页 ") and " 失败:" in content

def run_test():
    print("=== 1. 测试联网搜索 (Tavily) ===")
    query = "大语言模型产生幻觉(Hallucination)的最新解决思路"
    search_results = search_web(query, max_results=2)
    
    for idx, res in enumerate(search_results):
        print(f"\n[结果 {idx+1}]")
        print(f"标题: {res['title']}")
        print(f"URL: {res['url']}")
        print(f"摘要: {res['content'][:100]}...")
        
    if not search_results:
        print("未找到结果，请检查网络或 API Key。退出测试。")
        return False

    print("\n=== 2. 测试深度阅读并存入向量库 (Jina + Qdrant) ===")
    rag = RAGManager() # 初始化 RAG 管理器
    
    # 提取第一条搜索结果的 URL 进行深度读取
    target_url = search_results[0]['url']
    print(f"\n正在抓取正文: {target_url} ...")
    
    markdown_content = read_webpage(target_url)
    if is_fetch_error(markdown_content):
        print(f"正文抓取失败，跳过入库: {markdown_content}")
        return False

    if len(markdown_content) < 200:
        print("正文内容过短，疑似抓取失败。")
        return False

    print(f"抓取成功！总字数: {len(markdown_content)}")
    print("正文预览:", markdown_content[:200].replace('\n', ' '))
    
    print("\n正在将正文向量化并存入 Qdrant...")
    rag.add_document(text=markdown_content, source_url=target_url)
    
    print("\n=== 3. 测试本地 RAG 召回 ===")
    question = "目前降低模型幻觉的方法有哪些？"
    print(f"提出问题: {question}")
    
    retrieved_docs = rag.search(query=question, top_k=2)
    if not retrieved_docs:
        print("召回为空，测试失败。")
        return False

    required_keys = {"score", "source", "text"}
    for idx, doc in enumerate(retrieved_docs):
        if not required_keys.issubset(doc):
            print(f"召回结果字段缺失: {doc}")
            return False
        print(f"\n[召回片段 {idx+1}] 相似度得分: {doc['score']:.4f}")
        print(f"来源: {doc['source']}")
        print(f"内容: {doc['text'][:150]}...")
    return True

if __name__ == "__main__":
    success = run_test()
    if not success:
        raise SystemExit(1)
    print("\n测试通过：搜索、抓取、入库、召回链路均正常。")