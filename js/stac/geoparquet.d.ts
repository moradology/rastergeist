import type { SearchStacOptions, StacFeatureCollection, StacSearchBackend, StacSearchRequest } from "./mosaic.js";
import type { PackInstaller, PackTrust, RequestScope } from "./header-pack.js";

export interface Partition {
  url: string;
  /** Exact object size. All byte ranges sent over HTTP are absolute. */
  size: number;
  validator?: string;
  bbox?: readonly [number, number, number, number];
  datetime?: readonly [string | null, string | null];
}
export interface PartitionManifest { partitions: readonly Partition[] }
export interface ParquetFile {
  readonly byteLength: number;
  /** Absolute offsets with an exclusive end. Concurrent adjacent slices are coalesced. */
  slice(start: number, end?: number): Promise<ArrayBuffer>;
}
export interface ColumnStats {
  min?: number | Date | string;
  max?: number | Date | string;
  nullCount?: number;
}
export interface RowWindow {
  /** Physical row offsets in the file, with an exclusive end. */
  rowStart: number;
  rowEnd: number;
  stats?: Record<string, ColumnStats>;
}
export interface ParquetFooter {
  columns: readonly string[];
  rowGroups: readonly RowWindow[];
}
export interface ParquetReader {
  /** The complete Thrift footer followed by its original length and PAR1 trailer. */
  readFooter(bytes: Uint8Array): ParquetFooter | Promise<ParquetFooter>;
  /** Optional statistics-bearing windows covering the group, in physical row order. */
  readPageIndex?(file: ParquetFile, footer: ParquetFooter, group: RowWindow, indexColumns: string[]):
    readonly RowWindow[] | undefined | Promise<readonly RowWindow[] | undefined>;
  /** Return decoded STAC-GeoParquet objects, with geometry decoded to GeoJSON. */
  readRows(file: ParquetFile, footer: ParquetFooter, window: RowWindow, columns: string[]): Promise<readonly Record<string, unknown>[]>;
}
export interface GeoParquetOptions {
  /** Manifest object or URL. Relative partition URLs are resolved against the manifest URL. */
  manifest: PartitionManifest | string;
  /** If omitted, lazily import the optional hyparquet peer. */
  reader?: ParquetReader;
  fetchImpl?: typeof fetch;
  fallbackBackend?: StacSearchBackend;
  installHeaderPack?: PackInstaller;
  packTrust?: PackTrust;
  /** Bounded tail read size (bytes) for 1-RTT small footer reads. Default 65536. */
  footerTailBytes?: number;
  /** Maximum number of partitions read concurrently. Default 4. */
  concurrency?: number;
  /**
   * Access scope (`createRequestContext`). Closing it clears the footer cache and aborts and
   * refuses searches; protected manifests and partitions bypass the HTTP cache and never
   * appear in error messages. Its routes sign manifest (`"parquet-manifest"`) and partition
   * (`"parquet-range"`) reads before `fetchImpl`; an auth denial or route rejection stops the
   * search without consulting `fallbackBackend`.
   */
  requests?: RequestScope;
}
export declare class GeoParquetBackend implements StacSearchBackend {
  constructor(options: GeoParquetOptions);
  search(req: StacSearchRequest, opts?: SearchStacOptions): Promise<StacFeatureCollection>;
}
