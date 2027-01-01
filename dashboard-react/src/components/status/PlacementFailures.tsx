import { useEffect, useRef } from 'react';
import styled from 'styled-components';
import type { RawStateResponse } from '../../store/endpoints/cluster';
import { useSkulkTranslation } from '../../i18n/tolgee';
import { placementFailureText, reportPlacementFailure } from '../../utils/placementFailure';

const History = styled.details`
  padding: 6px 16px;
  font-size: 0.875rem;
  overflow-wrap: anywhere;
  max-height: 28vh;
  overflow-y: auto;
  background: ${({ theme }) => theme.colors.surfaceElevated};
  border-bottom: 1px solid ${({ theme }) => theme.colors.border};
  summary { cursor: pointer; }
  ol { margin: 6px 0; padding-left: 20px; }
  li + li { margin-top: 6px; }
`;

interface Props {
  failures: RawStateResponse['instanceFailures'];
  details: RawStateResponse['instanceFailureDetails'];
  showHistory: boolean;
}

/** Keep history independent of the live-card panel. The first poll is a baseline, not a burst of alerts. */
export function PlacementFailures({ failures, details, showHistory }: Props) {
  const { t } = useSkulkTranslation();
  const previous = useRef<Set<string> | null>(null);
  useEffect(() => {
    if (!failures) return;
    const prior = previous.current;
    previous.current = new Set(failures.map(f => f.instanceId));
    if (!prior) return;
    for (const failure of failures) {
      if (failure.systemRole || prior.has(failure.instanceId)) continue;
      const detail = details?.[failure.instanceId];
      reportPlacementFailure(t, failure.modelId, detail?.reason ?? failure.errorCode,
        detail?.instance_id ?? failure.instanceId);
    }
  }, [failures, details, t]);
  const recent = failures?.filter(f => !f.systemRole);
  if (!showHistory || !recent?.length) return null;
  return <History>
    <summary>{t('placement.history', 'Recent model failures ({count})', { count: recent.length })}</summary>
    <ol>{recent.map(f => <li key={f.instanceId}>
      <time dateTime={f.recordedAt}>{new Date(f.recordedAt).toLocaleString()}</time>{' · '}
      {placementFailureText(t, f.modelId, details?.[f.instanceId]?.reason ?? f.errorCode)}
    </li>)}</ol>
  </History>;
}
