import { createMemo, onCleanup, type Accessor } from "solid-js";

/**
 * A live object URL for the current blob.
 *
 * A new URL is created when the blob changes, and each URL is revoked when it
 * is superseded or when the owning scope is disposed. The component therefore
 * never has to remember to release an image it no longer shows.
 */
export function createObjectUrl(
  blob: Accessor<Blob | undefined>,
): Accessor<string | undefined> {
  return createMemo(() => {
    const current = blob();
    if (!current) return undefined;
    const url = URL.createObjectURL(current);
    // Inside a computation, `onCleanup` runs before the next run and on
    // disposal: exactly the lifetime of the URL it releases.
    onCleanup(() => URL.revokeObjectURL(url));
    return url;
  });
}
