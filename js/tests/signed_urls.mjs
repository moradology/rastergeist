// Complete presigned query strings as each service's SDK emits them. `seed` varies the signature;
// where the scheme has a free-form credential field it also appears there verbatim.
import { createHash } from "node:crypto";

const digest = (seed, algorithm, encoding) => createHash(algorithm).update(String(seed)).digest(encoding);
const enc = encodeURIComponent;

/** AWS Signature Version 4 (temporary credentials) for `service`. */
export const sigV4 = (seed, service = "s3") => "X-Amz-Algorithm=AWS4-HMAC-SHA256" +
  `&X-Amz-Credential=AKIDEXAMPLE%2F20261216%2Fus-east-1%2F${service}%2Faws4_request` + "&X-Amz-Date=20261216T000000Z" +
  `&X-Amz-Expires=900&X-Amz-Security-Token=${enc(seed)}&X-Amz-SignedHeaders=host&X-Amz-Signature=${digest(seed, "sha256", "hex")}`;

/** AWS Signature Version 4 with the constants the AWS SDK for JavaScript v3 adds to a presigned GetObject. */
export const sigV4Sdk = seed => `X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&${sigV4(seed)}&x-amz-checksum-mode=ENABLED&x-id=GetObject`;

/** Google Cloud Storage V4. */
export const gcsV4 = seed => "X-Goog-Algorithm=GOOG4-RSA-SHA256" +
  "&X-Goog-Credential=reader%40project.iam.gserviceaccount.com%2F20261216%2Fauto%2Fstorage%2Fgoog4_request" +
  `&X-Goog-Date=20261216T000000Z&X-Goog-Expires=900&X-Goog-SignedHeaders=host&X-Goog-Signature=${digest(seed, "sha256", "hex").repeat(8)}`;

/** AWS Signature Version 2 with temporary credentials (an IAM role). */
export const sigV2Session = seed => `AWSAccessKeyId=ASIAIOSFODNN7EXAMPLE&Signature=${enc(digest(seed, "sha1", "base64"))}` +
  `&x-amz-security-token=${enc(`FwoGZXIvYXdzE/${seed}+w==`)}&Expires=1797379200`;

/** AWS Signature Version 2. */
export const sigV2 = seed => `AWSAccessKeyId=AKIAIOSFODNN7EXAMPLE&Expires=1797379200&Signature=${enc(digest(seed, "sha1", "base64"))}`;

/** CloudFront, with a canned (`Expires`) or a custom policy. */
export const cloudFront = (seed, custom = false) => {
  const text = digest(seed, "sha512", "base64url");
  return `${custom ? `Policy=${text}` : "Expires=1797379200"}&Signature=${text}__&Key-Pair-Id=K2JCJMDEHXQW5F`;
};

/** Google Cloud CDN signed URL. */
export const cloudCdn = seed => `Expires=1797379200&KeyName=key-1&Signature=${digest(seed, "sha1", "base64url")}=`;

/** Azure SAS signature: append to the grant fields (`sv`, `sp`, `sr`, ...). */
export const azureSig = seed => `sig=${enc(digest(seed, "sha256", "base64"))}`;

/** Azure service SAS for one blob. */
export const azureSas = seed => "sv=2022-11-02&spr=https&st=2026-12-16T00%3A00%3A00Z&se=2026-12-17T00%3A00%3A00Z&sr=b&sp=r&" + azureSig(seed);

/** Azure user delegation SAS for a container, as Planetary Computer issues it. */
export const azureUserSas = seed => "st=2026-12-16T00%3A00%3A00Z&se=2026-12-17T00%3A00%3A00Z&sp=rl&sv=2024-05-04&sr=c" +
  "&skoid=0a1b2c3d-0000-4000-8000-000000000000&sktid=0a1b2c3d-0000-4000-8000-000000000001" +
  `&skt=2026-12-16T00%3A00%3A00Z&ske=2026-12-17T00%3A00%3A00Z&sks=b&skv=2024-05-04&${azureSig(seed)}`;
