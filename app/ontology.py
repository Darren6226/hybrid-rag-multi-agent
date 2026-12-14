"""领域本体：图谱 schema 的唯一事实来源。

三类使用方：
1. 抽取端（app/rag.py）：约束节点标签与关系类型，并给出关系判定指令；
2. 校验端：domain/range 检查、同义关系归一、实体别名归一，并统计违规；
3. 查询端：生成 Cypher prompt 的 schema 段（替代手写关系清单）。

设计边界：这是轻量领域本体（类型系统 + 约束 + 同义词），
不做 OWL/DL 推理，也不承担实体消歧，只做别名归一。
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

ONTOLOGY_VERSION = "v1.2"


@dataclass(frozen=True)
class EntityType:
    name: str
    description: str


@dataclass(frozen=True)
class RelationType:
    name: str
    domain: Tuple[str, ...]
    range: Tuple[str, ...]
    description: str
    symmetric: bool = False


# ============================================================
# 本体内容
# ============================================================

ENTITY_TYPES: Tuple[EntityType, ...] = (
    EntityType("Company", "企业、厂商、供应商、代工厂、竞争对手"),
    EntityType("Person", "创始人、高管等人物"),
    EntityType("Technology", "技术方案、操作系统、芯片、电池与智驾系统"),
    EntityType("Product", "对外发布或销售的具体产品型号、车型与品牌"),
    EntityType("Location", "国家、地区、城市"),
    EntityType("Organization", "高校、研究机构、基金会等非企业组织"),
)

RELATION_TYPES: Tuple[RelationType, ...] = (
    RelationType(
        "FOUNDED_BY", ("Company",), ("Person",),
        "公司由某人创立",
    ),
    RelationType(
        "FOUNDED_IN", ("Company",), ("Location",),
        "公司成立地点",
    ),
    RelationType(
        "HAS_TECHNOLOGY", ("Company",), ("Technology",),
        "公司掌握、自研或量产的技术（吸收旧标签 DEVELOPS）",
    ),
    RelationType(
        "USES_TECHNOLOGY", ("Product",), ("Technology",),
        "产品采用或搭载的技术，区别于公司拥有的技术",
    ),
    RelationType(
        "HAS_PRODUCT", ("Company",), ("Product",),
        "公司发布或销售的具体产品型号",
    ),
    RelationType(
        "PARTNER_OF", ("Company", "Organization"), ("Company", "Organization"),
        "联合研发、渠道、生态合作；不用于单纯供货",
        symmetric=True,
    ),
    RelationType(
        "SUPPLIES", ("Company",), ("Company",),
        "供货或代工关系，方向为供应商 -> 客户",
    ),
    RelationType(
        "COMPETES_WITH", ("Company",), ("Company",),
        "直接竞争关系",
        symmetric=True,
    ),
    RelationType(
        "OPERATES_IN", ("Company",), ("Location",),
        "已有业务、销售网络或生产基地（吸收旧标签 EXPANDS_TO）",
    ),
    RelationType(
        "SUBSIDIARY_OF", ("Company",), ("Company",),
        "子公司 -> 母公司",
    ),
)

# 规范名 -> 文本中可能出现的其他写法
ENTITY_ALIASES = {
    "小米": ("小米科技", "小米集团", "小米公司", "Xiaomi"),
    "华为": ("华为技术", "华为公司", "HUAWEI"),
    "苹果": ("苹果公司", "Apple"),
    "三星": ("三星电子", "Samsung"),
    "比亚迪": ("比亚迪汽车", "BYD"),
    "台积电": ("台湾积体电路", "TSMC"),
    "高通": ("Qualcomm",),
    "英伟达": ("NVIDIA",),
    "宁德时代": ("CATL",),
    "徕卡": ("Leica",),
    "博世": ("Bosch",),
    "谷歌": ("Google",),
    "微软": ("Microsoft",),
    "赛力斯": ("Seres",),
    "丰田": ("Toyota",),
    "特斯拉": ("Tesla",),
}

# 历史自由抽取中出现的同义关系 -> 规范关系
RELATION_SYNONYMS = {
    "DEVELOPS": "HAS_TECHNOLOGY",
    "PRODUCES": "HAS_PRODUCT",
    "PARTNERS_WITH": "PARTNER_OF",
    "PARTNERSHIP_WITH": "PARTNER_OF",
    "COOPERATES_WITH": "PARTNER_OF",
    "EXPANDS_TO": "OPERATES_IN",
    "SUPPLIER_OF": "SUPPLIES",
}

# 自由抽取中出现的实体标签 -> 规范标签
LABEL_SYNONYMS = {
    "Brand": "Product",
    "Model": "Product",
    "ProductModel": "Product",
    "Smartphone": "Product",
    "Chip": "Technology",
    "Chipset": "Technology",
    "OS": "Technology",
    "OperatingSystem": "Technology",
    "University": "Organization",
    "Institution": "Organization",
    "ResearchInstitute": "Organization",
    "Supplier": "Company",
    "Manufacturer": "Company",
    "Enterprise": "Company",
}

# 抽取端附加指令：只写本体无法用 domain/range 表达出来的判定规则
EXTRACTION_INSTRUCTIONS = (
    "关系判定规则：\n"
    "- 明确供货、代工关系用 SUPPLIES，方向必须是供应商 -> 客户。\n"
    "- 联合研发、渠道、生态合作等非供货型伙伴用 PARTNER_OF。\n"
    "- 同一事实不要同时抽成 SUPPLIES 和 PARTNER_OF。\n"
    "- 公司拥有、自研或量产的技术用 HAS_TECHNOLOGY；\n"
    "  产品搭载或采用的技术用 USES_TECHNOLOGY（Product -> Technology）。\n"
    "- 已有业务、销售网络、生产基地统一用 OPERATES_IN，不要新建“扩张”类关系。\n"
    "- 技术、系统、芯片归为 Technology；具体产品型号、车型和品牌归为 Product。\n"
    "- 实体名称使用规范全称，不要使用“该公司”“其”等代词。\n"
    "SUPPLIES 方向示例（务必按“供应商 -> 客户”输出）：\n"
    "- 三星为苹果供应 OLED 屏幕 -> (三星)-[:SUPPLIES]->(苹果)\n"
    "- 台积电为苹果代工 M 系列芯片 -> (台积电)-[:SUPPLIES]->(苹果)\n"
    "- 宁德时代为小米供应电池 -> (宁德时代)-[:SUPPLIES]->(小米)\n"
    "- 英伟达向比亚迪供应自动驾驶芯片 -> (英伟达)-[:SUPPLIES]->(比亚迪)\n"
    "- 比亚迪为苹果代工手机零部件 -> (比亚迪)-[:SUPPLIES]->(苹果)"
)

_LEGAL_SUFFIXES = ("股份有限公司", "有限责任公司", "有限公司", "集团", "公司")

_ENTITY_INDEX = {entity.name: entity for entity in ENTITY_TYPES}
_RELATION_INDEX = {relation.name: relation for relation in RELATION_TYPES}


def _build_alias_index() -> dict:
    index = {}
    for canonical, aliases in ENTITY_ALIASES.items():
        index[canonical.lower()] = canonical
        for alias in aliases:
            index[alias.lower()] = canonical
    return index


_ALIAS_INDEX = _build_alias_index()
_LABEL_INDEX = {
    re.sub(r"[\s_]", "", label).lower(): canonical
    for label, canonical in LABEL_SYNONYMS.items()
}


# ============================================================
# 抽取端约束
# ============================================================

def allowed_nodes() -> List[str]:
    """LLMGraphTransformer 的 allowed_nodes。"""
    return [entity.name for entity in ENTITY_TYPES]


def allowed_relationships() -> List[Tuple[str, str, str]]:
    """LLMGraphTransformer 的 allowed_relationships（domain × range 全组合）。"""
    return [
        (head, relation.name, tail)
        for relation in RELATION_TYPES
        for head in relation.domain
        for tail in relation.range
    ]


# ============================================================
# 归一与校验
# ============================================================

def canonical_label(name: str) -> Optional[str]:
    """实体标签归一：Brand/Model -> Product，Chip/OS -> Technology 等。"""
    text = str(name or "").strip()
    if not text:
        return None
    if text in _ENTITY_INDEX:
        return text
    return _LABEL_INDEX.get(re.sub(r"[\s_]", "", text).lower(), text)


def canonical_entity(name: str) -> str:
    """实体名归一：去空白、匹配别名、剥离公司后缀。"""
    text = re.sub(r"\s+", "", str(name or ""))
    if not text:
        return ""
    hit = _ALIAS_INDEX.get(text.lower())
    if hit:
        return hit
    for suffix in _LEGAL_SUFFIXES:
        if text.endswith(suffix) and len(text) > len(suffix):
            stripped = text[: -len(suffix)]
            return _ALIAS_INDEX.get(stripped.lower(), stripped)
    return text


def canonical_relation(name: str) -> Optional[str]:
    """关系名归一：大小写/连字符归一后查规范表与同义词表。"""
    key = re.sub(r"[\s\-]+", "_", str(name or "").strip().upper())
    if not key:
        return None
    if key in _RELATION_INDEX:
        return key
    return RELATION_SYNONYMS.get(key)


def validate_triple(head_type: str, relation: str, tail_type: str) -> bool:
    """校验三元组的 domain/range 是否成立；对称关系允许反向。"""
    canonical = canonical_relation(relation)
    if canonical is None:
        return False
    rel = _RELATION_INDEX[canonical]
    if head_type in rel.domain and tail_type in rel.range:
        return True
    if rel.symmetric and head_type in rel.range and tail_type in rel.domain:
        return True
    return False


# ============================================================
# 抽取结果后处理
# ============================================================

@dataclass
class SanitizeReport:
    relationships_total: int = 0
    relation_unknown: int = 0
    domain_range_invalid: int = 0
    relation_synonym: int = 0
    label_synonym: int = 0
    entity_alias: int = 0
    relationships_dropped: int = 0
    samples: List[str] = field(default_factory=list)

    def add_sample(self, sample: str, limit: int = 5) -> None:
        if len(self.samples) < limit:
            self.samples.append(sample)

    def merge(self, other: "SanitizeReport") -> None:
        self.relationships_total += other.relationships_total
        self.relation_unknown += other.relation_unknown
        self.domain_range_invalid += other.domain_range_invalid
        self.relation_synonym += other.relation_synonym
        self.label_synonym += other.label_synonym
        self.entity_alias += other.entity_alias
        self.relationships_dropped += other.relationships_dropped
        for sample in other.samples:
            self.add_sample(sample)

    def summary(self) -> str:
        return (
            f"关系 {self.relationships_total} 条 | 未知关系 {self.relation_unknown} | "
            f"端点类型不符 {self.domain_range_invalid} | 同义关系 {self.relation_synonym} | "
            f"标签归一 {self.label_synonym} | 实体归一 {self.entity_alias} | "
            f"丢弃 {self.relationships_dropped}"
        )


def _as_list(value) -> Optional[list]:
    """把可迭代对象转成 list；不可迭代时返回 None（测试替身/异常输出）。"""
    if value is None:
        return None
    try:
        return list(value)
    except TypeError:
        return None


def sanitize_graph_documents(graph_documents, enforce: bool = False):
    """按本体校验 GraphDocument。

    enforce=False（观察模式）：不改数据，只统计违规，供覆盖率评估；
    enforce=True（严格模式）：丢弃未知关系与端点类型不符的三元组，
    归一关系名与实体名，并移除孤立节点。
    """
    report = SanitizeReport()

    for graph_document in graph_documents:
        raw_relationships = _as_list(getattr(graph_document, "relationships", None))
        raw_nodes = _as_list(getattr(graph_document, "nodes", None))
        if raw_relationships is None:
            continue
        if not raw_relationships and not raw_nodes:
            continue

        kept_relationships = []
        used_node_ids = set()

        for relationship in raw_relationships:
            report.relationships_total += 1
            raw_relation = str(getattr(relationship, "type", "") or "")
            source = getattr(relationship, "source", None)
            target = getattr(relationship, "target", None)
            raw_head_type = getattr(source, "type", None)
            raw_tail_type = getattr(target, "type", None)
            head_type = canonical_label(raw_head_type)
            tail_type = canonical_label(raw_tail_type)
            if head_type != raw_head_type:
                report.label_synonym += 1
            if tail_type != raw_tail_type:
                report.label_synonym += 1

            source_id = str(getattr(source, "id", "") or "")
            target_id = str(getattr(target, "id", "") or "")
            source_canonical = canonical_entity(source_id)
            target_canonical = canonical_entity(target_id)
            if source_canonical != source_id:
                report.entity_alias += 1
            if target_canonical != target_id:
                report.entity_alias += 1

            relation = canonical_relation(raw_relation)
            if relation is None:
                report.relation_unknown += 1
                report.add_sample(f"未知关系: {head_type}-[{raw_relation}]->{tail_type}")
                if not enforce:
                    kept_relationships.append(relationship)
                continue

            if relation != raw_relation.strip().upper():
                report.relation_synonym += 1

            if not validate_triple(head_type, relation, tail_type):
                report.domain_range_invalid += 1
                report.add_sample(f"端点类型不符: {head_type}-[{relation}]->{tail_type}")
                if not enforce:
                    kept_relationships.append(relationship)
                continue

            if enforce:
                relationship.type = relation
                relationship.source.id = source_canonical
                relationship.source.type = head_type
                relationship.target.id = target_canonical
                relationship.target.type = tail_type
                used_node_ids.add(source_canonical)
                used_node_ids.add(target_canonical)
            kept_relationships.append(relationship)

        if enforce:
            report.relationships_dropped += len(raw_relationships) - len(kept_relationships)
            graph_document.relationships = kept_relationships

            kept_nodes = []
            seen_ids = set()
            for node in raw_nodes:
                node.id = canonical_entity(str(getattr(node, "id", "") or ""))
                node.type = canonical_label(getattr(node, "type", None))
                if node.id not in used_node_ids or node.id in seen_ids:
                    continue
                seen_ids.add(node.id)
                kept_nodes.append(node)
            graph_document.nodes = kept_nodes

    return graph_documents, report


# ============================================================
# 查询端渲染与版本指纹
# ============================================================

def render_schema() -> str:
    """渲染供 Cypher prompt 使用的 schema 段（本体唯一来源）。"""
    lines = ["实体类型（节点标签，必须严格使用）："]
    for entity in ENTITY_TYPES:
        lines.append(f"- {entity.name}: {entity.description}")

    lines.append("")
    lines.append("关系类型（方向必须严格遵循）：")
    for relation in RELATION_TYPES:
        head = "|".join(relation.domain)
        tail = "|".join(relation.range)
        suffix = "，对称关系" if relation.symmetric else ""
        lines.append(f"- ({head})-[:{relation.name}]->({tail}): {relation.description}{suffix}")

    lines.append("")
    lines.append("实体规范名（抽取与查询统一使用左侧名称）：")
    for canonical, aliases in ENTITY_ALIASES.items():
        lines.append(f"- {canonical} ← {'、'.join(aliases)}")

    lines.append("")
    lines.append("标签同义词（抽取结果统一归并为规范标签）：")
    for synonym, canonical in LABEL_SYNONYMS.items():
        lines.append(f"- {synonym} → {canonical}")

    return "\n".join(lines)


def fingerprint() -> str:
    """本体指纹：本体内容变化时触发图谱重建。"""
    payload = {
        "version": ONTOLOGY_VERSION,
        "entities": [(entity.name, entity.description) for entity in ENTITY_TYPES],
        "relations": [
            (relation.name, list(relation.domain), list(relation.range),
             relation.symmetric, relation.description)
            for relation in RELATION_TYPES
        ],
        "aliases": {canonical: list(aliases) for canonical, aliases in ENTITY_ALIASES.items()},
        "relation_synonyms": RELATION_SYNONYMS,
        "label_synonyms": LABEL_SYNONYMS,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
