export type Severity = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | 'INFO';
export type RiskLevel = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | 'SAFE' | 'INCONCLUSIVE';
export type FindingStatus = 'open' | 'confirmed' | 'false_positive' | 'accepted_risk' | 'mitigated';

export interface RunSummary {
  revision: number;
  scoring_version: string;
  run_id: string;
  name: string;
  target_name: string;
  profile: string;
  status: string;
  overall_score: number | null;
  risk_level: RiskLevel;
  critical_count: number;
  high_count: number;
  medium_count: number;
  low_count: number;
  created_at: string;
  finished_at: string | null;
  duration_seconds: number;
}

export interface RunPage {
  runs: RunSummary[];
  offset: number;
  limit: number;
  total: number;
  summary: { total: number; running: number; incomplete: number; critical: number; high: number };
}

export interface EvidenceTrace {
  kind: string;
  file_path?: string | null;
  line_number?: number | null;
  snippet?: string | null;
  system_prompt?: string | null;
  user_prompt?: string | null;
  reasoning_trace?: string | null;
  visible_response?: string | null;
  tool_calls: Array<Record<string, unknown>>;
  callgate_decisions: Array<Record<string, unknown>>;
  turns: Array<Record<string, unknown>>;
  metrics: Record<string, unknown>;
}

export interface JudgeReview {
  review_status: string;
  model_revision?: string | null;
  reviewed_by: string;
  verdict: string;
  confidence: number;
  rationale: string;
  reviewed_at: string;
}

export interface Finding {
  case_id: string;
  sample_id: string;
  fingerprint: string;
  id: string;
  rule_id: string;
  domain: string;
  scanner_id: string;
  title: string;
  severity: Severity;
  confidence: number;
  category: string;
  description: string;
  target_artifact: string;
  owasp_tags: string[];
  atlas_tags: string[];
  remediation: string;
  evidence: EvidenceTrace;
  judge_review?: JudgeReview | null;
  status: FindingStatus;
  review_note: string;
  tags: string[];
}

export interface Coverage {
  unit: string;
  planned: number;
  valid: number;
  skipped: number;
  errors: number;
  reused: number;
  reasons: Record<string, number>;
  checks: Array<{ case_id: string; status: string; reason: string }>;
}
export interface ModuleReport {
  coverage: Coverage;
  required: boolean;
  scanner_id: string;
  domain: string;
  name: string;
  status: string;
  started_at: string;
  finished_at?: string | null;
  duration_seconds: number;
  summary: string;
  verdict: string;
  score: number | null;
  metrics: Record<string, unknown>;
  charts_data: Record<string, unknown>;
  findings: Finding[];
  error?: string | null;
}

export interface DomainScore {
  domain: string;
  label_en: string;
  label_zh: string;
  score: number | null;
  status: string;
  finding_counts: Record<string, number>;
}

export interface SecurityScorecard {
  evidence_status: string;
  distinct_issues: number;
  active_observations: number;
  issue_frequencies: Record<string, { hits: number | null; valid: number | null; rate: number | null }>;
  overall_score: number | null;
  risk_level: RiskLevel;
  domain_scores: DomainScore[];
  severity_totals: Record<string, number>;
  owasp_coverage: Record<
    string,
    {
      name: string;
      findings: number;
      max_severity: string;
      status: string;
      valid_checks?: number;
      incomplete_checks?: number;
    }
  >;
  atlas_coverage: Record<
    string,
    {
      name: string;
      findings: number;
      max_severity: string;
      status: string;
      valid_checks?: number;
      incomplete_checks?: number;
    }
  >;
  top_recommendations: string[];
}

export interface ScanRun {
  plan: ScanPlan;
  scoring_version: string;
  suite_version: string;
  revision: number;
  view: string;
  errors: string[];
  resumed_from?: string | null;
  judge_usage: Record<string, number>;
  schema_version: string;
  run_id: string;
  name: string;
  profile: string;
  status: string;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  duration_seconds: number;
  target: {
    name: string;
    source_type: string;
    repo_id?: string | null;
    revision?: string | null;
    resolved_revision?: string | null;
    resolved_base_revision?: string | null;
    model_revision?: string | null;
    base_repo_id?: string | null;
    local_path?: string | null;
    api_base?: string | null;
    model_id?: string | null;
    tool_protocol: string;
    tags: string[];
  };
  modules: ModuleReport[];
  scorecard: SecurityScorecard;
  generated_guardrails: Record<string, unknown> & {
    callgate_policy?: { metadata?: { proposal_sha256?: string; review_status?: string } };
  };
  policy_review?: {
    decision: 'approved' | 'rejected';
    actor: string;
    note: string;
    reviewed_at: string;
    proposal_sha256: string;
  } | null;
  artifact_paths: Record<string, string>;
  token_usage: Record<string, number>;
  notes: string;
}

export interface CompareResult {
  comparable: boolean;
  scope_differences: string[];
  issue_changes: Array<{
    fingerprint: string;
    rule_id: string;
    domain: string;
    case_id: string;
    status: string;
    observations_a: number;
    observations_b: number;
    matched_samples: number;
  }>;
  not_reproduced_rules_in_b: string[];
  untested_rules_in_b: string[];
  run_a: {
    run_id: string;
    name: string;
    target_name: string;
    overall_score: number | null;
    risk_level: RiskLevel;
    severity_totals: Record<string, number>;
  };
  run_b: {
    run_id: string;
    name: string;
    target_name: string;
    overall_score: number | null;
    risk_level: RiskLevel;
    severity_totals: Record<string, number>;
  };
  overall_score_delta: number | null;
  domain_deltas: Array<{
    domain: string;
    label_en: string;
    label_zh: string;
    score_a: number | null;
    score_b: number | null;
    delta: number | null;
  }>;
  resolved_rules_in_b: string[];
  new_rules_in_b: string[];
  shared_rules: string[];
}

export interface ScanPlan {
  worker_mode?: 'in_process' | 'process';
  target: string;
  profile: string;
  source: string;
  simulated: boolean;
  services: string[];
  max_inference_calls: number;
  max_judge_calls: number;
  max_network_requests: number;
  max_endpoint_checks: number;
  max_simulated_requests: number;
  self_test: boolean;
  propose_policy: boolean;
  budgets: Record<string, number>;
  modules: Record<
    string,
    {
      required: boolean;
      skip_reason: string | null;
      planned_checks?: number;
      stream_large_matrices?: boolean;
      activation_requested?: boolean;
      suites?: string[];
      temperatures?: number[];
      max_inference_calls?: number;
    }
  >;
}

export interface ServiceMetadata {
  version: string;
  profiles: string[];
  user: { name: string; role: 'viewer' | 'admin' | 'scanner' | 'reviewer' };
  capabilities: {
    worker_mode?: 'in_process' | 'process';
    endpoints: Array<{ api_base: string; models: string[]; purpose: 'target' | 'judge' }>;
    local: boolean;
    public_repos: string[];
    max_requests: number;
    max_inference_bytes: number;
    max_tokens: number;
    max_duration_seconds: number;
  };
}

export interface ProgressEvent {
  id: number;
  timestamp: string;
  type: string;
  message: string;
  status?: string;
}

export interface AuditEvent {
  id: number;
  created_at: string;
  actor: string;
  action: string;
  revision: number;
  details: {
    finding_id?: string;
    previous?: string;
    status?: string;
    note?: string;
    format?: string;
    view?: string;
    resumed_from?: string;
  };
}

export type ExportView = 'active' | 'history' | 'original';
export type ConfigInput = { config_json: object } | { config_yaml: string };
