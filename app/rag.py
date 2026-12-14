"""
RAG 模块 — 懒加载设计

所有文档加载、索引构建、数据库连接均延迟到首次调用时执行。
通过 get_vectorstore() / get_cypher_chain() / get_graph() 访问，
内部由 threading.Lock 保证线程安全。
"""

import os
import glob
import threading
import logging
import hashlib
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import (graph_llm, llm, embeddings, NEO4J_URL, MILVUS_URI,
                        NEO4J_USERNAME, NEO4J_PASSWORD, MILVUS_HOST, MILVUS_PORT,
                        GRAPH_STRICT_MODE)
from app.ontology import (
    EXTRACTION_INSTRUCTIONS,
    SanitizeReport,
    allowed_nodes,
    allowed_relationships,
    fingerprint as ontology_fingerprint,
    render_schema,
    sanitize_graph_documents,
)

logger = logging.getLogger(__name__)

# ============================================================
# 模块级占位变量（初始为 None，init_rag() 后赋值）
# ============================================================
vectorstore = None
cypher_chain = None
graph = None
processed_documents: List[Document] = []

# 懒加载控制
_initialized = False
_init_lock = threading.Lock()

# 多模态 PDF 解析支持（可选）
MULTIMODAL_SUPPORT = False
try:
    from app.multimodal_pdf_parser import MultimodalPDFParser, MultimodalIndexer
    MULTIMODAL_SUPPORT = True
except ImportError:
    logger.info("多模态解析模块未加载，将使用传统PDF解析")


# ============================================================
# 文档处理辅助函数
# ============================================================

def _load_documents() -> List[Document]:
    """加载并分块所有文档（company.txt + PDF）"""
    from app.pdf_extractor import PDFExtractor
    from app.enhanced_chunking import create_enhanced_chunker

    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    company_txt_path = os.path.normpath(os.path.join(current_dir, "doc", "company.txt"))
    pdf_dir = os.path.normpath(os.path.join(current_dir, "pdf"))
    pdf_paths = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))

    logger.info("启动增强文档分块系统...")
    logger.info("策略：语义分块 + 元信息增强 | 参数：max_chunk_size=400, min_chunk_size=200, breakpoint_threshold=92")

    enhanced_chunker = create_enhanced_chunker(
        strategy="semantic_metadata",
        max_chunk_size=400,
        min_chunk_size=200,
    )

    # --- 企业文档 ---
    company_documents: List[Document] = []
    if os.path.exists(company_txt_path):
        logger.info("处理企业知识库文档：%s", company_txt_path)
        with open(company_txt_path, "r", encoding="utf-8") as f:
            content = f.read()
        company_documents = enhanced_chunker.chunk_document(content, company_txt_path)
        logger.info("企业文档增强分块完成，生成 %d 个文档块", len(company_documents))
    else:
        logger.warning("找不到企业文档 %s", company_txt_path)

    # --- PDF 文档（pdf/ 目录下所有 PDF） ---
    pdf_documents: List[Document] = []
    if not pdf_paths:
        logger.warning("pdf/ 目录下未找到 PDF 文档（%s）", pdf_dir)
    for pdf_path in pdf_paths:
        logger.info("处理 PDF 文档：%s", pdf_path)
        try:
            if MULTIMODAL_SUPPORT:
                logger.info("使用多模态 PDF 解析器...")
                parser = MultimodalPDFParser(enable_ocr=False, min_image_size=100)
                doc = parser.parse(pdf_path)
                multimodal_chunks = doc.to_chunks(chunk_size=500, chunk_overlap=50)
                for chunk in multimodal_chunks:
                    metadata = {
                        "source": pdf_path,
                        "page": chunk["metadata"].get("page", 0),
                        "content_type": chunk["content_type"],
                        **{k: v for k, v in chunk["metadata"].items()
                           if k not in ("source", "page", "content_type")},
                    }
                    pdf_documents.append(Document(page_content=chunk["content"], metadata=metadata))
                logger.info("多模态解析完成，累计生成 %d 个文档块", len(pdf_documents))
            else:
                logger.info("使用传统 PDF 提取器...")
                pdf_extractor = PDFExtractor(enable_tables=False)
                pdf_text, pdf_metadata = pdf_extractor.extract_text(pdf_path, method="auto")
                logger.info("PDF 提取完成，方法：%s，文本长度：%d 字符",
                            pdf_metadata["extraction_method"], len(pdf_text))
                chunked_docs = enhanced_chunker.chunk_document(pdf_text, pdf_path)
                pdf_documents.extend(chunked_docs)
                logger.info("PDF 增强分块完成，本文件生成 %d 个文档块", len(chunked_docs))
        except Exception as e:
            logger.error("PDF 处理失败: %s", e, exc_info=True)

    all_documents = company_documents + pdf_documents
    logger.info("总计文档块数: %d (企业:%d, PDF:%d)",
                len(all_documents), len(company_documents), len(pdf_documents))
    return all_documents


_GRAPH_MAX_WORKERS = 5
_GRAPH_TOTAL_BUDGET = 300


def _build_graph_index(graph_conn, txt_documents: List[Document]) -> list:
    """对 TXT 文档并行构建 Neo4j 图索引，返回 graph_documents 列表

    多文档并发处理（max_workers=5），单文档 LLM 调用超时由 graph_llm.request_timeout 兜底。
    某文档超时或失败不影响其他文档，不阻塞后续向量索引构建。
    抽取受 app.ontology 约束：allowed_nodes / allowed_relationships 限定标签与关系，
    抽取结果再按 domain/range 校验并按 GRAPH_STRICT_MODE 决定是否清理。
    """
    from langchain_experimental.graph_transformers import LLMGraphTransformer
    from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeout
    import time

    logger.info("正在构建图知识库索引... (并行 %d 个文档块, max_workers=%d)",
                len(txt_documents), _GRAPH_MAX_WORKERS)
    logger.info("本体约束：%d 类实体，%d 条合法关系组合，模式=%s",
                len(allowed_nodes()), len(allowed_relationships()),
                "严格" if GRAPH_STRICT_MODE else "观察")
    # 库级 strict_mode 固定关闭：它会在标签/关系归一前静默丢弃，
    # 导致 Brand->Product 这类同义词无法保留；过滤统一由本体后校验执行。
    graph_transformer = LLMGraphTransformer(
        llm=graph_llm,
        allowed_nodes=allowed_nodes(),
        allowed_relationships=allowed_relationships(),
        strict_mode=False,
        ignore_tool_usage=True,
        additional_instructions=EXTRACTION_INSTRUCTIONS,
    )

    all_graph_documents = []
    ontology_report = SanitizeReport()
    processed = 0
    total_start = time.time()

    def _process_doc(doc):
        return graph_transformer.convert_to_graph_documents([doc])

    executor = ThreadPoolExecutor(max_workers=_GRAPH_MAX_WORKERS)
    future_to_idx = {
        executor.submit(_process_doc, doc): idx
        for idx, doc in enumerate(txt_documents, 1)
    }

    try:
        for future in as_completed(future_to_idx, timeout=_GRAPH_TOTAL_BUDGET):
            idx = future_to_idx[future]
            try:
                gd = future.result()
                gd, doc_report = sanitize_graph_documents(gd, enforce=GRAPH_STRICT_MODE)
                ontology_report.merge(doc_report)
                all_graph_documents.extend(gd)
                graph_conn.add_graph_documents(gd)
                processed += 1
                logger.info("文档 %d/%d 完成，提取 %d 个图文档", idx, len(txt_documents), len(gd))
            except Exception as e:
                processed += 1
                logger.warning("文档 %d 处理失败: %s，跳过", idx, str(e)[:100])
    except FutureTimeout:
        remaining = len(txt_documents) - processed
        logger.warning("图索引构建超过总时间预算 %ds，取消剩余 %d 个任务", _GRAPH_TOTAL_BUDGET, remaining)
        for f in future_to_idx:
            f.cancel()
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    total_elapsed = time.time() - total_start
    logger.info("图索引构建完成！图文档数: %d (总耗时 %.1fs)", len(all_graph_documents), total_elapsed)
    if ontology_report.relationships_total:
        logger.info("本体校验（%s）：%s",
                    "严格" if GRAPH_STRICT_MODE else "观察", ontology_report.summary())
        for sample in ontology_report.samples:
            logger.info("  违规样本: %s", sample)
        if not GRAPH_STRICT_MODE and (
            ontology_report.relation_unknown or ontology_report.domain_range_invalid
        ):
            logger.warning(
                "观察模式保留了违规三元组；确认本体覆盖率后设 GRAPH_STRICT_MODE=true 并重建图索引"
            )
    return all_graph_documents


def _load_txt_documents() -> List[Document]:
    """只加载 doc/ 下的 TXT 文档块（图索引语料），不解析 PDF。

    图抽取需要比向量检索更细的块：语义分块在 embedding 不可用时会退化成
    少量大块，导致实体关系召回不足，因此这里改用固定 800 字的递归分块。
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    _, doc_dir, _ = _get_project_dirs()
    txt_paths = sorted(glob.glob(os.path.join(doc_dir, "*.txt")))
    if not txt_paths:
        logger.warning("doc/ 目录下未找到 TXT 文档：%s", doc_dir)
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    documents: List[Document] = []
    for txt_path in txt_paths:
        with open(txt_path, "r", encoding="utf-8") as f:
            content = f.read()
        chunks = splitter.split_text(content)
        documents.extend(
            Document(page_content=text, metadata={"source": txt_path}) for text in chunks
        )
        logger.info("图语料分块：%s -> %d 块", os.path.basename(txt_path), len(chunks))
    return documents


def _ensure_entity_constraints(graph_conn):
    """为每类实体创建 id 唯一约束，避免重复节点并加速 MERGE。"""
    for label in allowed_nodes():
        try:
            graph_conn.query(
                f"CREATE CONSTRAINT {label.lower()}_id_unique IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
            )
        except Exception as error:  # noqa: BLE001 - 约束失败不阻断构图
            logger.warning("创建 %s 唯一约束失败: %s", label, str(error)[:120])


def rebuild_graph_index(graph_conn=None, txt_documents=None) -> int:
    """按当前本体清空并重建图索引，返回写入的图文档数。

    触发条件由 _compute_graph_fingerprint() 判定：文档、本体或抽取模式变化。
    """
    if graph_conn is None:
        from langchain_community.graphs import Neo4jGraph

        graph_conn = Neo4jGraph(
            url=NEO4J_URL, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, database="neo4j"
        )
    if txt_documents is None:
        txt_documents = _load_txt_documents()

    logger.info("开始重建图索引：清空旧图谱...")
    graph_conn.query("MATCH (n) DETACH DELETE n")
    _ensure_entity_constraints(graph_conn)

    documents = _build_graph_index(graph_conn, txt_documents)
    expected = len(txt_documents)
    if not documents:
        logger.error("图索引重建未产出任何图文档，不保存指纹，下次启动将重试")
    elif len(documents) < expected:
        logger.warning(
            "图索引部分失败：%d/%d 个文档块成功，不保存指纹，下次启动将重试",
            len(documents), expected,
        )
    else:
        _save_graph_fingerprint(_compute_graph_fingerprint())
    logger.info("图索引重建完成，图文档数：%d", len(documents))
    return len(documents)


def _build_cypher_chain(graph_conn, return_intermediate_steps: bool = False):
    """构建 GraphCypherQAChain"""
    from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain

    cypher_prompt_template = """You are a Neo4j Cypher expert. Generate syntactically correct Cypher queries.

Live database schema:
{schema}

Ontology (authoritative — use ONLY these labels and relationship types):
{ontology}

Important rules:
1. Entity ids store canonical short names (e.g. "小米", "华为"). ALWAYS use CONTAINS for partial matching:
   WHERE c.id CONTAINS '小米'
2. NEVER use undefined variables
3. ALWAYS start with MATCH keyword
4. Use OPTIONAL MATCH when relationships might not exist
5. Return meaningful columns with aliases
6. Do not invent node labels or relationship types outside the ontology
7. PARTNER_OF and COMPETES_WITH are symmetric: match without arrow direction
8. For "有哪些/哪些" listing questions, filter only by company; do NOT add category
   filters such as t.id CONTAINS '芯片' (technology names may not contain the category word)
9. Joint brands may be attached to either partner; when asked about a brand
   co-launched by two companies, check HAS_PRODUCT on both partners

Examples:
{examples}

Question: {question}
Cypher:"""

    improved_examples = [
        {"question": "都有哪些公司？", "query": "MATCH (c:Company) RETURN c.id as company"},
        {"question": "华为有哪些技术？",
         "query": "MATCH (c:Company)-[:HAS_TECHNOLOGY]->(t:Technology) WHERE c.id CONTAINS '华为' RETURN t.id as technology"},
        {"question": "华为有哪些自研芯片？",
         "query": "MATCH (c:Company)-[:HAS_TECHNOLOGY]->(t:Technology) WHERE c.id CONTAINS '华为' RETURN t.id as technology"},
        {"question": "苹果有哪些产品？",
         "query": "MATCH (c:Company)-[:HAS_PRODUCT]->(p:Product) WHERE c.id CONTAINS '苹果' RETURN p.id as product"},
        {"question": "小米与哪些公司有合作关系？",
         "query": "MATCH (c:Company)-[:PARTNER_OF]-(p) WHERE c.id CONTAINS '小米' RETURN p.id as partner"},
        {"question": "谁给小米供应电池？",
         "query": "MATCH (s:Company)-[:SUPPLIES]->(c:Company) WHERE c.id CONTAINS '小米' RETURN s.id as supplier"},
        {"question": "华为和赛力斯合作推出了什么品牌？",
         "query": "MATCH (h:Company)-[:PARTNER_OF]-(s:Company), (h)-[:HAS_PRODUCT]->(p:Product) WHERE h.id CONTAINS '华为' AND s.id CONTAINS '赛力斯' RETURN p.id as brand"},
        {"question": "三星给苹果供应什么？",
         "query": "MATCH (s:Company)-[:SUPPLIES]->(c:Company) WHERE s.id CONTAINS '三星' AND c.id CONTAINS '苹果' RETURN s.id as supplier, c.id as customer"},
        {"question": "小米SU7用了哪些技术？",
         "query": "MATCH (p:Product)-[:USES_TECHNOLOGY]->(t:Technology) WHERE p.id CONTAINS 'SU7' RETURN p.id as product, t.id as technology"},
        {"question": "苹果和三星是什么关系？",
         "query": "MATCH (a:Company)-[r]-(b:Company) WHERE a.id CONTAINS '苹果' AND b.id CONTAINS '三星' RETURN type(r) as relation"},
        {"question": "小米在哪些地区有业务？",
         "query": "MATCH (c:Company)-[:OPERATES_IN]->(l:Location) WHERE c.id CONTAINS '小米' RETURN l.id as location"},
        {"question": "哪些公司和小米竞争？",
         "query": "MATCH (c:Company)-[:COMPETES_WITH]-(r:Company) WHERE c.id CONTAINS '小米' RETURN r.id as competitor"},
    ]

    cypher_prompt = PromptTemplate(
        template=cypher_prompt_template,
        input_variables=["schema", "question"],
        partial_variables={
            "ontology": render_schema(),
            "examples": "\n".join(
                f"Question: {ex['question']}\nCypher: {ex['query']}" for ex in improved_examples
            ),
        },
    )

    return GraphCypherQAChain.from_llm(
        graph=graph_conn,
        cypher_llm=graph_llm,
        qa_llm=llm,
        cypher_prompt=cypher_prompt,
        # 关闭内置 Cypher 路径校正：CypherQueryCorrector 在复杂查询上会正则回溯卡死，
        # 本体 prompt 已限定标签与关系，非法查询由执行异常兜底。
        validate_cypher=False,
        allow_dangerous_requests=True,
        top_k=20,
        return_intermediate_steps=return_intermediate_steps,
    )


def _get_project_dirs():
    """获取项目根目录、doc目录、pdf目录"""
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return current_dir, os.path.join(current_dir, "doc"), os.path.join(current_dir, "pdf")


def _compute_doc_fingerprint() -> str:
    """计算源文档（doc/ + pdf/）的 SHA256 指纹，包含 metric 配置"""
    current_dir, doc_dir, pdf_dir = _get_project_dirs()
    hasher = hashlib.sha256()
    # 将 metric 配置写入指纹，metric 类型变更时自动触发重建
    hasher.update("COSINE".encode("utf-8"))
    for directory in [doc_dir, pdf_dir]:
        if os.path.isdir(directory):
            for filename in sorted(os.listdir(directory)):
                filepath = os.path.join(directory, filename)
                if os.path.isfile(filepath):
                    hasher.update(filename.encode("utf-8"))
                    with open(filepath, "rb") as f:
                        hasher.update(f.read())
    return hasher.hexdigest()


def _load_saved_fingerprint() -> Optional[str]:
    """读取上次保存的指纹，若不存在返回 None"""
    current_dir, _, _ = _get_project_dirs()
    fp_file = os.path.join(current_dir, ".rag_fingerprint")
    if os.path.exists(fp_file):
        with open(fp_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return None


def _save_fingerprint(fingerprint: str):
    """保存指纹到文件"""
    current_dir, _, _ = _get_project_dirs()
    fp_file = os.path.join(current_dir, ".rag_fingerprint")
    with open(fp_file, "w", encoding="utf-8") as f:
        f.write(fingerprint)


def _compute_graph_fingerprint() -> str:
    """图指纹 = 文档指纹 + 本体指纹 + 抽取模式，任一变化都触发重建。"""
    hasher = hashlib.sha256()
    hasher.update(_compute_doc_fingerprint().encode("utf-8"))
    hasher.update(ontology_fingerprint().encode("utf-8"))
    hasher.update(f"strict:{GRAPH_STRICT_MODE}".encode("utf-8"))
    return hasher.hexdigest()


def _load_saved_graph_fingerprint() -> Optional[str]:
    """读取上次保存的图指纹，若不存在返回 None"""
    current_dir, _, _ = _get_project_dirs()
    fp_file = os.path.join(current_dir, ".graph_fingerprint")
    if os.path.exists(fp_file):
        with open(fp_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return None


def _save_graph_fingerprint(fingerprint: str):
    """保存图指纹到文件"""
    current_dir, _, _ = _get_project_dirs()
    fp_file = os.path.join(current_dir, ".graph_fingerprint")
    with open(fp_file, "w", encoding="utf-8") as f:
        f.write(fingerprint)


def _graph_index_is_current(graph_conn) -> bool:
    """图指纹一致且图非空时复用，否则需要重建。"""
    if _load_saved_graph_fingerprint() != _compute_graph_fingerprint():
        return False
    existing = graph_conn.query("MATCH (n) RETURN count(n) as cnt")
    return bool(existing and existing[0].get("cnt", 0) > 0)


def _build_vectorstore(documents: List[Document]):
    """构建或复用 Milvus 向量索引（根据文档指纹判断）。

    包含以下健壮性措施：
    - 文档指纹缓存：未变化时直接复用，跳过向量化
    - 集合健康检查：加载失败时自动删除重建
    - 30秒超时 + 最多3次重试：避免长时间卡死
    - 清晰错误提示：告知用户如何手动修复
    """
    import threading
    from langchain_milvus import Milvus
    from pymilvus import connections, utility, Collection
    from pymilvus.exceptions import MilvusException

    MAX_RETRIES = 3
    LOAD_TIMEOUT = 30  # 秒

    def _safe_load_collection(coll: Collection) -> bool:
        """安全加载集合，带超时控制，返回是否成功"""
        result = {"success": False, "error": None}

        def _load_task():
            try:
                coll.load()
                result["success"] = True
            except MilvusException as e:
                result["error"] = str(e)
            except Exception as e:
                result["error"] = f"非Milvus异常: {e}"

        t = threading.Thread(target=_load_task, daemon=True)
        t.start()
        t.join(timeout=LOAD_TIMEOUT)
        if t.is_alive():
            result["error"] = f"加载超时（>{LOAD_TIMEOUT}秒），集合可能残损"
        return result

    def _try_load_existing_collection(collection_name: str) -> Optional[Milvus]:
        """尝试加载已有集合，进行健康检查"""
        try:
            coll = Collection(collection_name)
            coll.release()  # 确保先释放
            load_result = _safe_load_collection(coll)
            if load_result["success"]:
                logger.info("集合 %s 加载成功，状态健康", collection_name)
                vs = Milvus(
                    embedding=embeddings,
                    collection_name=collection_name,
                    connection_args={"host": MILVUS_HOST, "port": MILVUS_PORT},
                    enable_dynamic_field=True,
                )
                logger.info("向量索引加载完成（复用模式）")
                return vs
            else:
                logger.warning("集合 %s 加载失败: %s，将重建", collection_name, load_result["error"])
                try:
                    Collection(collection_name).drop()
                    logger.info("残损集合已删除")
                except Exception:
                    pass
                return None
        except MilvusException as e:
            logger.warning("集合 %s 状态异常（%s），将重建", collection_name, e)
            try:
                Collection(collection_name).drop()
            except Exception:
                pass
            return None
        except Exception as e:
            logger.warning("集合 %s 健康检查失败: %s，将重建", collection_name, e)
            try:
                Collection(collection_name).drop()
            except Exception:
                pass
            return None

    def _create_and_load_collection(documents: List[Document], collection_name: str) -> Milvus:
        """创建新集合、向量化、加载（分步执行以便控制加载超时）"""
        logger.info("准备向量化 %d 个文档块...", len(documents))

        # 步骤1：创建 collection（不自动加载），使用 COSINE 度量语义相似度
        vs = Milvus.from_documents(
            documents=documents,
            collection_name=collection_name,
            embedding=embeddings,
            connection_args={"host": MILVUS_HOST, "port": MILVUS_PORT},
            drop_old=False,
            enable_dynamic_field=True,
            auto_id=True,
            index_params={
                "metric_type": "COSINE",
                "index_type": "AUTOINDEX",
            },
        )

        # 步骤2：手动加载集合（使用安全加载）
        coll = Collection(collection_name)
        # 注：新创建的 collection 默认未加载，release() 是安全空操作
        coll.release()

        load_result = _safe_load_collection(coll)
        if not load_result["success"]:
            raise RuntimeError(
                f"集合加载失败: {load_result['error']}\n"
                f"建议：请执行以下命令修复：\n"
                f"  docker-compose -f docker-compose-rag.yml restart milvus\n"
                f"  确认 Docker 分配给 Milvus 的内存 >= 2GB\n"
                f"  然后重新运行 python main.py"
            )
        logger.info("集合 %s 加载成功", collection_name)
        return vs

    # ---- 主逻辑 ----
    logger.info("正在检查 Milvus 向量索引状态...")
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT, timeout=30)
    logger.info("Milvus 默认连接已初始化")

    collection_name = "company_milvus"
    current_fingerprint = _compute_doc_fingerprint()
    saved_fingerprint = _load_saved_fingerprint()

    # 情况1：集合存在 + 指纹一致 → 尝试复用
    if utility.has_collection(collection_name):
        if saved_fingerprint and current_fingerprint == saved_fingerprint:
            logger.info("检测到已有集合且文档未变化，跳过向量化，直接加载集合")
            logger.info("文档指纹: %s", current_fingerprint[:16] + "...")
            vs = _try_load_existing_collection(collection_name)
            if vs is not None:
                return vs
            # 加载失败，进入重建流程
            logger.info("复用失败，将进入重建流程")
        else:
            # 指纹变化 → 删除旧集合重建
            logger.info("检测到文档已变化（指纹不匹配），重建向量索引")
            logger.info("  旧指纹: %s", (saved_fingerprint or "无")[:16] + "..." if saved_fingerprint else "无")
            logger.info("  新指纹: %s", current_fingerprint[:16] + "...")
            try:
                Collection(collection_name).drop()
                logger.info("旧集合已删除")
            except Exception as cleanup_error:
                logger.warning("删除旧集合时出错（可忽略）: %s", cleanup_error)
    else:
        logger.info("未检测到已有集合，将创建新集合")
        logger.info("文档指纹: %s", current_fingerprint[:16] + "...")

    # 情况2/3：新建集合 或 重建
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            vs = _create_and_load_collection(documents, collection_name)
            _save_fingerprint(current_fingerprint)
            logger.info("向量索引构建完成，共 %d 个文档块", len(documents))
            logger.info("文档指纹已保存: %s", current_fingerprint[:16] + "...")
            return vs
        except Exception as e:
            last_error = e
            logger.warning("第 %d/%d 次尝试失败: %s", attempt, MAX_RETRIES, e)
            if attempt < MAX_RETRIES:
                logger.info("正在重试...")
                try:
                    if utility.has_collection(collection_name):
                        Collection(collection_name).drop()
                    connections.disconnect("default")
                    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT, timeout=30)
                except Exception:
                    pass

    # 所有重试均失败
    error_msg = (
        f"向量索引构建失败（已重试 {MAX_RETRIES} 次）\n"
        f"最后错误: {last_error}\n"
        f"\n"
        f"请执行以下命令修复：\n"
        f"  1. docker-compose -f docker-compose-rag.yml restart milvus\n"
        f"  2. 确认 Docker 分配给 Milvus 的内存 >= 2GB\n"
        f"  3. 删除残留数据（可选）: docker-compose -f docker-compose-rag.yml down -v\n"
        f"  4. 重新运行: python main.py\n"
    )
    raise RuntimeError(error_msg)


# ============================================================
# 核心初始化函数
# ============================================================

def init_rag(force: bool = False):
    """
    初始化 RAG 系统（文档加载 → 图索引 → 向量索引）。

    线程安全，仅执行一次（除非 force=True）。
    """
    global vectorstore, cypher_chain, graph, processed_documents, _initialized

    with _init_lock:
        if _initialized and not force:
            logger.info("RAG 系统已初始化，跳过重复初始化")
            return

        logger.info("=" * 50)
        logger.info("RAG 系统初始化开始")
        logger.info("=" * 50)

        # ===== 提前检查向量索引状态 =====
        collection_name = "company_milvus"

        # 先连接 Milvus
        from pymilvus import connections, utility, Collection
        logger.info("正在检查 Milvus 向量索引状态...")
        connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT, timeout=30)
        logger.info("Milvus 默认连接已初始化")

        # 计算指纹
        current_fingerprint = _compute_doc_fingerprint()
        saved_fingerprint = _load_saved_fingerprint()

        # 情况1：集合存在 + 指纹一致 → 尝试复用，直接加载，无需文档加载
        if utility.has_collection(collection_name):
            if saved_fingerprint and current_fingerprint == saved_fingerprint:
                logger.info("检测到已有集合且文档未变化，跳过文档加载，直接加载集合")
                logger.info("文档指纹: %s", current_fingerprint[:16] + "...")
                from langchain_milvus import Milvus
                try:
                    # 加载向量索引
                    coll = Collection(collection_name)
                    coll.release()
                    coll.load()
                    vs = Milvus(
                        embedding_function=embeddings,
                        collection_name=collection_name,
                        connection_args={"host": MILVUS_HOST, "port": MILVUS_PORT},
                        enable_dynamic_field=True,
                    )
                    vectorstore = vs
                    logger.info("向量索引加载完成（复用模式）")

                    # === Neo4j / 图索引 复用部分 ===
                    from langchain_community.graphs import Neo4jGraph
                    graph_conn = Neo4jGraph(
                        url=NEO4J_URL, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, database="neo4j"
                    )
                    logger.info("Neo4j 连接成功")
                    graph = graph_conn

                    _ensure_entity_constraints(graph_conn)
                    if _graph_index_is_current(graph_conn):
                        logger.info("图索引指纹一致，跳过图索引构建")
                    else:
                        logger.info("图索引不存在或指纹不一致，按当前本体重建图索引...")
                        rebuild_graph_index(graph_conn, _load_txt_documents())
                    cypher_chain = _build_cypher_chain(graph_conn)
                    logger.info("Cypher Chain 构建成功")

                    _initialized = True
                    logger.info("=" * 50)
                    logger.info("RAG 系统初始化完成（复用模式）")
                    logger.info("=" * 50)
                    return
                except Exception:
                    logger.info("复用失败，将进入重建流程")
            else:
                # 指纹变化或无保存指纹 → 删除旧集合重建
                logger.info("检测到文档已变化（指纹不匹配）或无保存指纹，将重建向量索引")
                try:
                    Collection(collection_name).drop()
                    logger.info("旧集合已删除")
                except Exception as cleanup_error:
                    logger.warning("删除旧集合时出错（可忽略）: %s", cleanup_error)
        else:
            logger.info("未检测到已有集合，将创建新集合")

        # ===== 情况2/3：新建集合 或 重建 - 先加载文档 =====
        # 1. 加载文档
        all_documents = _load_documents()
        processed_documents = all_documents

        txt_documents = [d for d in all_documents if d.metadata.get("source", "").endswith(".txt")]
        pdf_documents = [d for d in all_documents if not d.metadata.get("source", "").endswith(".txt")]
        logger.info("GraphRAG 构建策略: TXT=%d 块(启用), PDF=%d 块(仅向量)", len(txt_documents), len(pdf_documents))

        # 2. Neo4j 连接 + 图索引
        graph_conn = None
        try:
            from langchain_community.graphs import Neo4jGraph
            graph_conn = Neo4jGraph(url=NEO4J_URL, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, database="neo4j")
            logger.info("Neo4j 连接成功")
        except Exception as e:
            logger.error("Neo4j 连接失败: %s", e)

        graph = graph_conn

        if graph_conn:
            try:
                _ensure_entity_constraints(graph_conn)
                if _graph_index_is_current(graph_conn):
                    logger.info("图索引指纹一致，跳过图索引构建")
                elif txt_documents:
                    logger.info("图索引不存在或指纹不一致，按当前本体重建")
                    rebuild_graph_index(graph_conn, txt_documents)
                else:
                    logger.warning("无 TXT 文档，跳过图索引构建")
            except Exception as e:
                logger.error("图索引构建失败: %s", e, exc_info=True)

        # 3. Cypher QA Chain
        if graph_conn:
            try:
                cypher_chain = _build_cypher_chain(graph_conn)
            except Exception as e:
                logger.error("Cypher Chain 构建失败: %s", e)

        # 4. 向量索引构建（需要文档才能够重建）
        if all_documents:
            vectorstore = _build_vectorstore(all_documents)
        else:
            logger.warning("无文档，跳过向量索引构建")

        _initialized = True
        logger.info("=" * 50)
        logger.info("RAG 系统初始化完成")
        logger.info("=" * 50)


# ============================================================
# 懒加载访问函数
# ============================================================

def get_vectorstore():
    """获取向量存储（首次调用时自动初始化）"""
    global vectorstore
    if not _initialized:
        init_rag()
    if vectorstore is None:
        raise RuntimeError(
            "向量存储初始化失败，请在启动日志中查看具体错误原因，"
            "修复后重新运行 python main.py"
        )
    return vectorstore


def get_cypher_chain():
    """获取 Cypher QA Chain（首次调用时自动初始化）"""
    if not _initialized:
        init_rag()
    return cypher_chain


def get_graph():
    """获取 Neo4j 图连接（首次调用时自动初始化）"""
    if not _initialized:
        init_rag()
    return graph


def get_processed_documents() -> List[Document]:
    """获取已处理的文档列表"""
    if not _initialized:
        init_rag()
    return processed_documents


# ============================================================
# 独立功能：多模态 PDF 处理（不依赖初始化）
# ============================================================

def process_pdf_with_multimodal(
    pdf_path: str,
    enable_ocr: bool = False,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """使用多模态解析处理 PDF 文件"""
    if not os.path.exists(pdf_path):
        logger.warning("文件不存在: %s", pdf_path)
        return []

    if not MULTIMODAL_SUPPORT:
        logger.info("多模态解析不可用，使用传统解析方式")
        from app.pdf_extractor import PDFExtractor
        pdf_extractor = PDFExtractor(enable_tables=True)
        pdf_text, _ = pdf_extractor.extract_text(pdf_path)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", ".", "!", "?", "；", "，", " ", ""],
        )
        texts = splitter.split_text(pdf_text)
        return [Document(page_content=t, metadata={"source": pdf_path, "content_type": "text"}) for t in texts]

    logger.info("多模态解析 PDF: %s", os.path.basename(pdf_path))
    try:
        parser = MultimodalPDFParser(enable_ocr=enable_ocr, min_image_size=100)
        doc = parser.parse(pdf_path)
        chunks = doc.to_chunks(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        documents = []
        for chunk in chunks:
            metadata = {
                "source": pdf_path,
                "page": chunk["metadata"].get("page", 0),
                "content_type": chunk["content_type"],
                **{k: v for k, v in chunk["metadata"].items()
                   if k not in ("source", "page", "content_type")},
            }
            documents.append(Document(page_content=chunk["content"], metadata=metadata))
        logger.info("解析完成: %d 个文档块", len(documents))
        return documents
    except Exception as e:
        logger.error("解析失败: %s", e)
        return []


__all__ = [
    "init_rag",
    "get_vectorstore",
    "get_cypher_chain",
    "get_graph",
    "get_processed_documents",
    "process_pdf_with_multimodal",
    "rebuild_graph_index",
    # 向后兼容：直接访问模块变量
    "vectorstore",
    "cypher_chain",
    "graph",
    "processed_documents",
]
