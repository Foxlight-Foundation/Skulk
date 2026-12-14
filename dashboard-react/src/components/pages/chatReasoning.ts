// Copyright 2026 Foxlight Foundation

/** Every reasoning effort the chat API accepts, lowest first. */
const REASONING_EFFORT_ORDER = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh'];

/**
 * The effort a model with its own effort scale thinks at when none is chosen.
 *
 * Mirrors the API's own mapping: the model's default effort when the model
 * accepts it, otherwise the lowest accepted level at or above that default,
 * otherwise the highest level the model accepts.
 *
 * @param levels Efforts the model accepts while thinking, lowest first.
 * @param defaultEffort The model's default effort from its capability profile.
 * @returns The effort to preselect, or `null` when the model declares no levels.
 */
export function defaultReasoningEffort(levels: readonly string[], defaultEffort: string | undefined): string | null {
  if (levels.length === 0) return null;
  if (defaultEffort && levels.includes(defaultEffort)) return defaultEffort;
  const floor = REASONING_EFFORT_ORDER.indexOf(defaultEffort ?? '');
  const atOrAbove = levels.find((level) => REASONING_EFFORT_ORDER.indexOf(level) >= floor && floor >= 0);
  return atOrAbove ?? levels[levels.length - 1];
}

/**
 * The effort the next request asks for.
 *
 * @param levels Efforts the model accepts while thinking, lowest first.
 * @param chosen The level the user picked, if any.
 * @param defaultEffort The model's default effort from its capability profile.
 * @returns The chosen level when the model accepts it, else the model's default level.
 */
export function effectiveReasoningEffort(
  levels: readonly string[], chosen: string | null, defaultEffort: string | undefined,
): string | null {
  if (chosen && levels.includes(chosen)) return chosen;
  return defaultReasoningEffort(levels, defaultEffort);
}
