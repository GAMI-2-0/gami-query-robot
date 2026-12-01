locals {
  # Container apps are capped at 32 characters; the managed environment allows 60.
  shortname = substr(var.environment, 0, 4)

  name            = "${var.app_name}-${var.environment}"
  robot_app_names = { for k in keys(var.robots) : k => "destiny-${k}-robot-${local.shortname}-app" }

  # Keys are kept short to fit the container app name limit, so they don't always match the `robot` CLI task.
  robot_tasks = {
    query     = "query-match"
    unmatch   = "query-unmatch"
    prefilter = "prefilter"
    llm       = "llm"
  }
  minimum_resource_tags = {
    "Created by"  = var.created_by
    "Environment" = var.environment
    "Owner"       = var.owner
    "Project"     = var.project
    "Region"      = var.region
  }
}
