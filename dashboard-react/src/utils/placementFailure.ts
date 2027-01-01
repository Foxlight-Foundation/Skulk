import { addToast } from '../hooks/useToast';
import type { SkulkTranslate } from '../i18n/tolgee';

/** Describe only known categories. Neither logs nor unknown codes belong in a notification. */
export function placementFailureText(t: SkulkTranslate, model: string, reason?: string) {
  switch (reason) {
    case 'unsupported_projector':
      return t('placement.projector', '{model} couldn’t start. This version of llama.cpp can’t read its vision projector. Update Skulk on the computer loading the model.', { model });
    case 'unsupported_architecture':
      return t('placement.architecture', '{model} couldn’t start. This version of llama.cpp doesn’t support its architecture. Update Skulk on the computer loading the model.', { model });
    case 'insufficient_memory':
      return t('placement.memory', '{model} ran out of memory while loading. Free memory or try a smaller model or context window.', { model });
    case 'engine_start_timeout':
      return t('placement.timeout', '{model} took too long to start. Check the engine log on the computer loading it.', { model });
    case 'engine_start_failed':
    case 'runner_crashed':
      return t('placement.stopped', 'The engine stopped while running {model}. Check the engine log on the computer loading it.', { model });
    case 'runner_unresponsive':
    case 'runner_wedged':
      return t('placement.unresponsive', 'The computer running {model} stopped responding. Check its GPU and engine log.', { model });
    case 'node_unavailable':
      return t('placement.offline', 'The computer running {model} went offline. Reconnect it or choose a different computer.', { model });
    case 'engine_install_failed':
      return t('placement.install', 'Skulk couldn’t install the engine for {model}. Check the engine update and free disk space.', { model });
    case 'download_failed':
      return t('placement.download', 'Skulk couldn’t fetch the files for {model}. Check the source connection and free disk space.', { model });
    case 'model_trust_rejected':
      return t('placement.trust', 'Skulk blocked {model}. Review the model’s code requirements and your trust settings.', { model });
    default:
      return t('placement.failed', 'Skulk couldn’t start {model}. Check connected computers, compatible engines and available memory.', { model });
  }
}

const announced = new Set<string>();

/** Deduplicate the placement reply and subsequent cluster polls, even after dismissal. */
export function reportPlacementFailure(t: SkulkTranslate, model: string, reason?: string, receipt?: string) {
  if (receipt) {
    if (announced.has(receipt)) return;
    announced.add(receipt);
    if (announced.size > 256) announced.delete(announced.values().next().value!);
  }
  addToast({ type: 'error', message: placementFailureText(t, model, reason), persistent: true });
}
