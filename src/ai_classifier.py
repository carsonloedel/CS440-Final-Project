import argparse
import csv
import hashlib
import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def request_json(base_url, route, payload=None, timeout=30):
    """Send a JSON request to the local Ollama server."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + route,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    if "error" in result:
        raise ValueError(f"Ollama error: {result['error']}")
    return result


def validate_prediction(prediction, allowed):
    """Reject malformed labels instead of silently changing their meaning."""
    if not isinstance(prediction, dict):
        raise ValueError("Prediction must be a JSON object")
    if set(prediction) != {"categories", "explanation"}:
        raise ValueError("Prediction must contain categories and explanation")

    categories = prediction["categories"]
    if not isinstance(categories, list) or not categories:
        raise ValueError("categories must be a nonempty list")
    if any(not isinstance(category, str) for category in categories):
        raise ValueError("Every category must be a string")
    if len(categories) != len(set(categories)):
        raise ValueError("Duplicate category labels")
    if set(categories) - set(allowed):
        raise ValueError("Prediction contains unknown category labels")
    if "other" in categories and len(categories) != 1:
        raise ValueError("other cannot be combined with another category")

    explanation = prediction["explanation"]
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("explanation must be a nonempty string")
    return prediction


class AIClassifier:
    def __init__(self, config, taxonomy):
        self.config = config
        self.allowed = [category["id"] for category in taxonomy["categories"]]
        if not self.allowed or len(self.allowed) != len(set(self.allowed)):
            raise ValueError("Taxonomy category ids must be nonempty and unique")
        if "other" not in self.allowed:
            raise ValueError("Taxonomy must define other")
        if config["attempts"] < 1 or config["timeout_seconds"] <= 0:
            raise ValueError("attempts and timeout_seconds must be positive")

        options = config["options"]
        maximum = options["num_ctx"] - options["num_predict"] - 2048
        if not 1000 <= config["max_input_bytes"] <= maximum:
            raise ValueError(
                "Input budget must leave room for output and prompt overhead"
            )

        self.schema = {
            "type": "object",
            "properties": {
                                "categories": {
                    "anyOf": [
                        {
                            "type": "array",
                            "items": {"type": "string", "enum": ["other"]},
                            "minItems": 1,
                            "maxItems": 1,
                        },
                        {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    category
                                    for category in self.allowed
                                    if category != "other"
                                ],
                            },
                            "minItems": 1,
                            "uniqueItems": True,
                        },
                    ],
                },
                "explanation": {"type": "string"},
            },
            "required": ["categories", "explanation"],
            "additionalProperties": False,
        }

        # Use shared definitions and rules, omitting sample-specific example names.
        guidance = {
            "categories": [
                {
                    key: category[key]
                    for key in ("id", "name", "description")
                }
                for category in taxonomy["categories"]
            ],
            "labeling_rules": taxonomy.get("labeling_rules", []),
            "ambiguous_cases": taxonomy.get("ambiguous_cases", []),
        }
        self.system_prompt = (
            config["prompt"].strip()
            + "\n\nTAXONOMY:\n"
            + json.dumps(guidance, ensure_ascii=False)
            + "\n\nOUTPUT SCHEMA:\n"
            + json.dumps(self.schema, ensure_ascii=False)
        )

    def prepare_input(self, skill):
        """Bound serialized UTF-8 input and record which fields were shortened."""
        fields = {
            key: str(skill.get(key) or "").replace("\r\n", "\n").replace("\r", "\n")
            for key in ("name", "description", "content")
        }
        truncated = []
        marker = "\n[TRUNCATED]\n"
        limit = self.config["max_input_bytes"]

        def serialize():
            return json.dumps(fields, ensure_ascii=False)

        def size():
            return len(
                (self.system_prompt + serialize()).encode("utf-8")
            )

        # Preserve name/description whenever possible; shorten content first.
        for key in ("content", "description", "name"):
            while fields[key] and size() > limit:
                raw = fields[key].encode("utf-8")
                excess = size() - limit
                target = max(0, len(raw) - max(excess, 32))
                marker_bytes = marker.encode("utf-8")

                if target > len(marker_bytes):
                    prefix = raw[:target - len(marker_bytes)].decode(
                        "utf-8", errors="ignore"
                    )
                    fields[key] = prefix + marker
                else:
                    fields[key] = ""

                if key not in truncated:
                    truncated.append(key)

        if size() > limit:
            raise ValueError("Prompt alone exceeds the configured input budget")
        return serialize(), truncated, size()

    def classify_skill(self, skill):
        """Classify one skill, retrying API errors and invalid responses."""
        user_text, truncated, input_bytes = self.prepare_input(skill)
        payload = {
            "model": self.config["model"],
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_text},
            ],
            "format": self.schema,
            "stream": False,
            "think": False,
            "options": self.config["options"],
        }

        last_error = ""
        for attempt in range(self.config["attempts"]):
            try:
                response = request_json(
                    self.config["base_url"],
                    "/api/chat",
                    payload,
                    self.config["timeout_seconds"],
                )
                if (
                    response.get("done") is not True
                    or response.get("done_reason") != "stop"
                ):
                    raise ValueError(
                        "Model response incomplete or output limit reached"
                    )

                prediction = validate_prediction(
                    json.loads(response["message"]["content"]),
                    self.allowed,
                )
                return {
                    **prediction,
                    "truncated_fields": truncated,
                    "input_bytes": input_bytes,
                    "attempts": attempt + 1,
                }
            except (OSError, ValueError, KeyError, TypeError) as error:
                last_error = f"{type(error).__name__}: {error}"
                if attempt + 1 < self.config["attempts"]:
                    time.sleep(2 ** attempt)

        raise RuntimeError(
            f"Classification failed after retries: {last_error}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/ai_classifier.yaml"
    )
    parser.add_argument(
        "--categories", type=Path, default=ROOT / "config/categories.yaml"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data/processed/skills_sample_500_seed42.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/ai_classification.jsonl",
    )
    parser.add_argument(
        "--limit", type=int, default=5, help="First N skills; 0 means all"
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit cannot be negative")

    metadata_path = args.output.with_suffix(".meta.json")
    if args.output.exists() or metadata_path.exists():
        parser.error("Output exists. Choose a new --output filename.")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    taxonomy = yaml.safe_load(args.categories.read_text(encoding="utf-8"))
    classifier = AIClassifier(config, taxonomy)

    with args.input.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"name", "description", "content", "content_hash"}
        if not required.issubset(reader.fieldnames or []):
            parser.error(f"Input CSV must contain {sorted(required)}")
        rows = list(reader)

    if args.limit:
        rows = rows[:args.limit]

    hashes = [row["content_hash"] for row in rows]
    if (
        not rows
        or len(set(hashes)) != len(hashes)
        or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes)
    ):
        parser.error(
            "Input must contain rows with unique SHA-256 content_hash values"
        )

    # Check the server/model before creating output files.
    tags = request_json(config["base_url"], "/api/tags")
    model = next(
        (model for model in tags["models"] if model["name"] == config["model"]),
        None,
    )
    if model is None:
        parser.error(f"Model missing. Run: ollama pull {config['model']}")

    version = request_json(config["base_url"], "/api/version")
    metadata = {
        "config": config,
        "taxonomy": taxonomy,
        "system_prompt": classifier.system_prompt,
        "schema": classifier.schema,
        "model_digest": model["digest"],
        "ollama_version": version["version"],
        "input_file_sha256": hashlib.sha256(
            args.input.read_bytes()
        ).hexdigest(),
        "selected_content_hashes": hashes,
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }
    run_id = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    metadata.update(
        run_id=run_id,
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    failures = 0
    with args.output.open("x", encoding="utf-8") as output:
        for index, skill in enumerate(rows, 1):
            record = {
                "name": skill["name"],
                "content_hash": skill["content_hash"],
                "model": config["model"],
                "run_id": run_id,
            }
            try:
                record.update(
                    classifier.classify_skill(skill),
                    status="ok",
                    error=None,
                )
            except (RuntimeError, ValueError) as error:
                failures += 1
                record.update(
                    status="error",
                    categories=None,
                    explanation=None,
                    error=str(error),
                )

            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            print(
                f"{index}/{len(rows)} {record['status']}: {skill['name']}",
                flush=True,
            )

    print(
        f"Saved {len(rows) - failures} predictions; {failures} failures. "
        f"Metadata: {metadata_path}"
    )
    return int(failures > 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(
            f"Setup failed: {error}. Check Ollama, config, and input paths."
        )