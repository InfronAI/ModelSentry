import { createContext, useContext } from 'react';
import type { ServiceMetadata } from './types';

export const ServiceContext = createContext<ServiceMetadata | null>(null);
export function useService() {
  const info = useContext(ServiceContext);
  if (!info) throw new Error('Service metadata unavailable.');
  const role = info.user.role;
  return {
    ...info,
    canScan: role === 'admin' || role === 'scanner',
    canReview: role === 'admin' || role === 'reviewer',
    canDelete: role === 'admin',
  };
}
export const label = (id: string) => id.replace(/_/g, ' ');
export const countLabel = (n: number, one: string, many = one + 's') => n + ' ' + (n === 1 ? one : many);
export const formatNumber = (n: number | null | undefined) => (n == null ? 'N/A' : String(n));
export const stageLabel: Record<string, string> = {
  supply_chain: 'Supply chain',
  weight_whitebox: 'Weight comparison',
  agent_backdoor: 'Agent behavior',
  alignment_injection: 'Alignment and injection',
  code_privacy: 'Code and privacy',
  runtime_guardrails: 'Endpoint posture',
};
