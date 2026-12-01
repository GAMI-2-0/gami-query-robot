variable "app_name" {
  description = "Name for the shared resources (resource group, identity, container app environment) and the ACR image repository. Container apps are named separately."
  type        = string
  default     = "destiny-inclusion-robot"
}

variable "environment" {
  description = "The environment this stack is being deployed to. Also passed to the app as ENV."
  type        = string
  validation {
    condition     = contains(["development", "staging", "production"], var.environment)
    error_message = "Allowed values for environment are \"development\", \"staging\", or \"production\"."
  }
}

variable "region" {
  description = "The Azure region resources will be deployed into"
  type        = string
  default     = "swedencentral"
}

variable "budget_code" {
  description = "Budget code for tagging resource groups. Required tag for resource groups"
  type        = string
}

variable "created_by" {
  description = "Creator of this infrastructure"
  type        = string
}

variable "owner" {
  description = "Owner email for this infrastructure"
  type        = string
}

variable "project" {
  description = "Project name for tagging"
  type        = string
  default     = "DESTINY"
}

# Robots
variable "robots" {
  description = "One container app per entry. local.robot_tasks maps each key to the `robot` CLI subcommand the container runs."
  type = map(object({
    robot_id         = string
    memory           = optional(string, "1Gi")
    replicas         = optional(number, 1)
    interval_seconds = optional(number, 30)
    batch_size       = optional(number, 500)
    # Batches in flight per container; lets one worker prompt while another does repository I/O.
    concurrent_batches = optional(number, 1)
    extra_env          = optional(map(string), {})
  }))
  validation {
    condition     = toset(keys(var.robots)) == toset(["query", "unmatch", "prefilter", "llm"])
    error_message = "var.robots must have exactly the keys \"query\", \"unmatch\", \"prefilter\" and \"llm\"."
  }
}

variable "robot_secrets" {
  description = "HMAC secret each robot uses with the DESTINY repository, keyed to match var.robots."
  type        = map(string)
  sensitive   = true
}

variable "extra_env" {
  description = "Environment variables applied to every robot."
  type        = map(string)
  default     = {}
}

# DESTINY repository
variable "destiny_repository_url" {
  description = "DESTINY repository API endpoint the robots poll"
  type        = string
}

# LLM
variable "llm_max_concurrent_prompts" {
  description = "Maximum LLM prompts in flight per container. Divide by replica count if the LLM robot is scaled out."
  type        = number
  default     = 100
}

variable "llm_prompts_per_minute" {
  description = "LLM prompts per minute per container, against the Foundry deployment quota. Divide by replica count if the LLM robot is scaled out."
  type        = number
  default     = 1200
}

variable "llm_azure_api_base" {
  description = "Base URL for Azure OpenAI"
  type        = string
}

variable "llm_azure_api_key" {
  description = "API key for Azure OpenAI"
  type        = string
  sensitive   = true
}

# Prefilter model
variable "model_blob_url" {
  description = "Full URL of the serialised prefilter model blob, which the deploy workflow bakes into the image. The Actions service principal needs the Storage Blob Data Reader role on it."
  type        = string
}

variable "otel_enabled" {
  description = "Whether to export traces to Honeycomb."
  type        = bool
  default     = true
}

variable "honeycomb_api_key" {
  description = "Honeycomb ingest key (x-honeycomb-team). Empty disables export."
  type        = string
  default     = ""
  sensitive   = true
}

variable "honeycomb_trace_endpoint" {
  description = "Honeycomb OTLP/HTTP traces endpoint."
  type        = string
  default     = "https://api.honeycomb.io/v1/traces"
}

# Container Registry (shared)
variable "shared_container_registry_name" {
  description = "The name of the shared container registry"
  type        = string
}

variable "shared_resource_group_name" {
  description = "The resource group containing the shared container registry"
  type        = string
}

# GitHub Actions
variable "github_repo" {
  description = "GitHub repository for Actions OIDC"
  type        = string
  default     = "destiny-evidence/impact-case-1-robot-inclusion"
}

variable "github_owner_id" {
  description = "Immutable numeric ID of the GitHub organisation."
  type        = string
}

variable "github_app_id" {
  description = "GitHub App ID for configuring repository environments"
  type        = string
}

variable "github_app_installation_id" {
  description = "GitHub App installation ID"
  type        = string
}

variable "github_app_pem" {
  description = "GitHub App private key PEM file contents"
  type        = string
  sensitive   = true
}
