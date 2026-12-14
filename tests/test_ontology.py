"""本体定义层单元测试（不依赖 Neo4j / LLM）。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.ontology import (
    ENTITY_TYPES,
    RELATION_TYPES,
    allowed_nodes,
    allowed_relationships,
    canonical_entity,
    canonical_label,
    canonical_relation,
    fingerprint,
    render_schema,
    sanitize_graph_documents,
    validate_triple,
)


def test_allowed_nodes_match_entity_types():
    assert allowed_nodes() == [entity.name for entity in ENTITY_TYPES]


def test_relations_only_reference_known_entities():
    known = {entity.name for entity in ENTITY_TYPES}
    for relation in RELATION_TYPES:
        assert set(relation.domain) <= known
        assert set(relation.range) <= known


def test_allowed_relationships_cover_every_domain_range_pair():
    expected = sum(
        len(relation.domain) * len(relation.range) for relation in RELATION_TYPES
    )
    assert len(allowed_relationships()) == expected
    assert ("Company", "SUPPLIES", "Company") in allowed_relationships()


def test_validate_triple_rejects_wrong_endpoint():
    assert validate_triple("Company", "SUPPLIES", "Company")
    assert validate_triple("Product", "USES_TECHNOLOGY", "Technology")
    assert not validate_triple("Technology", "SUPPLIES", "Company")
    assert not validate_triple("Company", "USES_TECHNOLOGY", "Technology")
    assert not validate_triple("Company", "UNKNOWN_RELATION", "Company")


def test_symmetric_relation_accepts_reversed_direction():
    assert validate_triple("Company", "PARTNER_OF", "Organization")
    assert validate_triple("Organization", "PARTNER_OF", "Company")


def test_canonical_relation_maps_legacy_synonyms():
    assert canonical_relation("DEVELOPS") == "HAS_TECHNOLOGY"
    assert canonical_relation("partners with") == "PARTNER_OF"
    assert canonical_relation("EXPANDS_TO") == "OPERATES_IN"
    assert canonical_relation("未知关系") is None


def test_canonical_entity_normalizes_aliases_and_suffix():
    assert canonical_entity("小米科技有限责任公司") == "小米"
    assert canonical_entity("TSMC") == "台积电"
    assert canonical_entity("苹果公司") == "苹果"


def test_canonical_label_maps_synonyms():
    assert canonical_label("Brand") == "Product"
    assert canonical_label("Chip") == "Technology"
    assert canonical_label("Company") == "Company"
    assert canonical_label("Unknown") == "Unknown"


def _relationship(raw_type, head_type, tail_type, head_id, tail_id):
    return SimpleNamespace(
        type=raw_type,
        source=SimpleNamespace(id=head_id, type=head_type),
        target=SimpleNamespace(id=tail_id, type=tail_type),
    )


def _document(relationships, nodes):
    return SimpleNamespace(relationships=list(relationships), nodes=list(nodes))


def test_observation_mode_reports_without_mutating():
    relationship = _relationship("DEVELOPS", "Company", "Technology", "小米科技", "120W快充")
    document = _document(
        [relationship],
        [SimpleNamespace(id="小米科技", type="Company"),
         SimpleNamespace(id="120W快充", type="Technology")],
    )

    documents, report = sanitize_graph_documents([document], enforce=False)

    assert documents[0].relationships[0].type == "DEVELOPS"
    assert documents[0].nodes[0].id == "小米科技"
    assert report.relationships_total == 1
    assert report.relation_synonym == 1
    assert report.entity_alias == 1
    assert report.relationships_dropped == 0


def test_strict_mode_normalizes_and_drops_invalid():
    valid = _relationship("DEVELOPS", "Company", "Technology", "小米科技", "120W快充")
    wrong_endpoint = _relationship("SUPPLIES", "Technology", "Company", "120W快充", "小米科技")
    unknown = _relationship("WORKS_AT", "Company", "Person", "小米科技", "雷军")
    orphan = SimpleNamespace(id="北京", type="Location")
    nodes = [
        SimpleNamespace(id="小米科技", type="Company"),
        SimpleNamespace(id="120W快充", type="Technology"),
        orphan,
    ]
    document = _document([valid, wrong_endpoint, unknown], nodes)

    documents, report = sanitize_graph_documents([document], enforce=True)

    relationships = documents[0].relationships
    assert [item.type for item in relationships] == ["HAS_TECHNOLOGY"]
    assert {node.id for node in documents[0].nodes} == {"小米", "120W快充"}
    assert report.relationships_total == 3
    assert report.domain_range_invalid == 1
    assert report.relation_unknown == 1
    assert report.relationships_dropped == 2


def test_strict_mode_relabels_brand_to_product():
    relationship = _relationship("HAS_PRODUCT", "Company", "Brand", "赛力斯", "问界M7")
    document = _document(
        [relationship],
        [SimpleNamespace(id="赛力斯", type="Company"),
         SimpleNamespace(id="问界M7", type="Brand")],
    )

    documents, report = sanitize_graph_documents([document], enforce=True)

    assert [item.type for item in documents[0].relationships] == ["HAS_PRODUCT"]
    assert documents[0].relationships[0].target.type == "Product"
    assert {node.type for node in documents[0].nodes} == {"Company", "Product"}
    assert report.label_synonym == 1


def test_sanitize_tolerates_unreadable_documents():
    documents, report = sanitize_graph_documents([SimpleNamespace()], enforce=True)

    assert len(documents) == 1
    assert report.relationships_total == 0


def test_render_schema_contains_ontology():
    schema = render_schema()
    for entity in ENTITY_TYPES:
        assert entity.name in schema
    for relation in RELATION_TYPES:
        assert relation.name in schema


def test_fingerprint_is_stable_sha256():
    first = fingerprint()
    assert first == fingerprint()
    assert len(first) == 64
    int(first, 16)


def test_entity_constraints_cover_all_labels():
    from app.rag import _ensure_entity_constraints

    connection = MagicMock()
    _ensure_entity_constraints(connection)

    assert connection.query.call_count == len(allowed_nodes())
    statement = connection.query.call_args_list[0].args[0]
    assert "IF NOT EXISTS" in statement
    assert "REQUIRE n.id IS UNIQUE" in statement


def test_graph_index_current_requires_fingerprint_and_nodes(monkeypatch):
    from app import rag

    monkeypatch.setattr(rag, "_load_saved_graph_fingerprint", lambda: "fp")
    monkeypatch.setattr(rag, "_compute_graph_fingerprint", lambda: "fp")

    connection = MagicMock()
    connection.query.return_value = [{"cnt": 3}]
    assert rag._graph_index_is_current(connection)

    connection.query.return_value = [{"cnt": 0}]
    assert not rag._graph_index_is_current(connection)

    connection.query.return_value = [{"cnt": 3}]
    monkeypatch.setattr(rag, "_compute_graph_fingerprint", lambda: "other")
    assert not rag._graph_index_is_current(connection)


def test_rebuild_only_saves_fingerprint_on_full_success(monkeypatch):
    from app import rag

    saved = []
    monkeypatch.setattr(rag, "_ensure_entity_constraints", lambda conn: None)
    monkeypatch.setattr(rag, "_save_graph_fingerprint", lambda fp: saved.append(fp))
    monkeypatch.setattr(rag, "_compute_graph_fingerprint", lambda: "fp")
    connection = MagicMock()
    documents = [object(), object()]

    monkeypatch.setattr(rag, "_build_graph_index", lambda conn, docs: docs[:1])
    assert rag.rebuild_graph_index(connection, documents) == 1
    assert saved == []

    monkeypatch.setattr(rag, "_build_graph_index", lambda conn, docs: docs)
    assert rag.rebuild_graph_index(connection, documents) == 2
    assert saved == ["fp"]
