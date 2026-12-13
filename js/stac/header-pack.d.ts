export interface PackCollection {
  id?: string;
  links?: Array<{rel?: string; href?: string}>;
}
export type HeaderPackOption = string | ((collection?: PackCollection) => string | undefined);
export type PackTrust = "verified" | "unverified";
export type PackInstaller = (bytes: Uint8Array, trust: PackTrust) => unknown;
export declare function urlKey(href: string): string;
export declare function discoverHeaderPack(option?: HeaderPackOption, collection?: PackCollection): string | undefined;
export declare class HeaderPackClient {
  constructor(url: string, options?: {fetchImpl?: typeof fetch; install?: PackInstaller; trust?: PackTrust; revision?: string; session?: unknown});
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
