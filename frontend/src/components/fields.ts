/** Shared look for text inputs and selects. */
export const fieldClass =
  "h-10 rounded-md border border-line-strong bg-canvas px-3 text-sm text-ink placeholder:text-ink-faint focus:border-ink focus:outline-none";

/** The native arrow ignores padding and theme, so selects draw their own. */
export const selectClass = `${fieldClass} appearance-none bg-no-repeat pr-7 bg-[position:right_0.5rem_center] bg-[size:0.75rem] bg-[image:var(--chevron)]`;
