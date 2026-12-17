export interface PackCollection {
  id?: string;
  links?: Array<{rel?: string; href?: string}>;
}
export type HeaderPackOption = string | ((collection?: PackCollection) => string | undefined);
export type PackTrust = "verified" | "unverified";
/** The access scope a pack was read under; a worker of another scope refuses the pack. */
export interface PackScope { scopeId: string }
export type PackInstaller = (bytes: Uint8Array, trust: PackTrust, scope?: PackScope) => unknown;
/**
 * The part of a `RequestContext` (rastergeist.js `createRequestContext`) catalog caches bind to.
 * Closing it clears directory, page and footer caches, aborts in-flight reads and refuses new ones.
 */
export interface RequestScope {
  readonly scopeId: string;
  readonly closed: boolean;
  readonly signal: AbortSignal;
  onClose(fn: () => unknown): () => void;
  isProtected(url: string): boolean;
  /**
   * A `fetch` applying the scope's request hooks to reads of `kind` (headers, credentials,
   * signatures, no redirects, single-flight 401/403 refresh); unrouted URLs pass through.
   */
  fetcher?(kind: "raster" | "child" | "stac-search" | "parquet-manifest" | "parquet-range" | "header-pack",
    fetchImpl?: typeof fetch): typeof fetch;
}
/** Path plus version selectors (`versionId`, `generation`, `snapshot`); signatures and other query parameters are dropped. */
export declare function urlKey(href: string): string;
export declare function scopedSignal(signal: AbortSignal | undefined, requests?: RequestScope | null): AbortSignal | undefined;
export declare function discoverHeaderPack(option?: HeaderPackOption, collection?: PackCollection): string | undefined;
export declare class HeaderPackClient {
  constructor(url: string, options?: {fetchImpl?: typeof fetch; install?: PackInstaller; trust?: PackTrust; revision?: string; session?: unknown; requests?: RequestScope});
  invalidate(): void;
  read(bbox: readonly [number,number,number,number], options?: {datetime?: string; signal?: AbortSignal; install?: PackInstaller; revision?: string; session?: unknown; forceRefresh?: boolean}): Promise<number>;
}
export interface EmbeddedHeader {
  payload: Uint8Array | ArrayBuffer;
  size: number;
  validator?: string;
  lastModified?: string;
}
export declare function embeddedHeaderPack(
  item: { id: string; assets: Record<string, {href: string; [key: string]: unknown}> },
  assetKey: string, value: EmbeddedHeader | Uint8Array | ArrayBuffer,
): Uint8Array | undefined;
