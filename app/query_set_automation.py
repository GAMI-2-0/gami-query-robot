"""
Print the query-set robot's automation, ready to register with the repository.

Run it with the robot's settings (it honours AUTOMATION_REQUIRED_ANNOTATION):

    docker run --rm --env-file .env.gami-query -v "$PWD/.configs/queries:/app/.configs/queries:ro" \
        gami-query-robot python -m app.query_set_automation

then POST the output to the repository's `/enhancement-requests/automations/` endpoint.
"""

import json

from app.robots.robot_00_query_set import EnhancementRunner


def main() -> None:
    automation = EnhancementRunner(name="query")._automation_query()  # noqa: SLF001
    print(json.dumps(automation.model_dump(mode="json"), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
