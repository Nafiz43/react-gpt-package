"""Per-article ModeX-inspired reconciliation with complete provenance."""
import re
from .similarity import complete_linkage
from .storage import digest


NEGATION = re.compile(r"\b(?:not|no|nor|never|cannot|avoid(?:s|ed|ing)?|without(?!\s+(?:delay|hesitation|exception|interruption|fail)\b))\b(?!\s+only\b|\s+later\s+than\b)|n['\u2019]t\b", re.IGNORECASE)


def negated(action):
    """Does the action carry a negation? The similarity metric drops these words, so it cannot tell "use X" from "do not use X"."""
    # ponytail: word presence, not scope. A wrong flag keeps two candidates apart; use an entailment model if that costs support.
    return bool(NEGATION.search(action))


def reconcile(articles, candidates, config, similarity, threshold):
    result = []
    for article in articles:
        pool = [r for r in candidates if r["article_id"] == article["article_id"]]
        if not pool:
            continue
        texts = [" ".join(r[k] for k in ("recommendation", "positive_impact", "evidence")) for r in pool]
        matrix = similarity.matrix(texts)
        for i in range(len(pool)):
            for j in range(i):
                if pool[i]["model"] == pool[j]["model"]:
                    matrix[i][j] *= config.intra_model_alpha
                    matrix[j][i] = matrix[i][j]
        flags = [negated(r["recommendation"]) for r in pool]
        for i in range(len(pool)):
            for j in range(len(pool)):
                if flags[i] != flags[j]:
                    matrix[i][j] = -1.0   # below every threshold: opposite actions never merge
        for indices in complete_linkage(matrix, threshold):
            models = sorted({pool[i]["model"] for i in indices})
            if len(models) < config.min_support:
                continue
            centroid = max(indices, key=lambda i: sum(matrix[i][j] for j in indices if i != j))
            item = pool[centroid]
            members = [pool[i] for i in sorted(indices)]
            result.append({**{k: v for k, v in article.items() if k != "text"},
                "cluster_id": digest(sorted(r["candidate_id"] for r in members))[:20],
                "support": len(models), "support_fraction": len(models) / len(config.models),
                "models_present": models, "actionable": item["recommendation"],
                "impact": item["positive_impact"], "evidence": item["evidence"],
                "centroid_confidence": item["confidence"], "centroid_chunk": item.get("chunk"),
                "avg_confidence": sum(r["confidence"] for r in members) / len(members),
                "members": members})
    return result
