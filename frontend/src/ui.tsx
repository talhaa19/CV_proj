import { useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import * as Dialog from "@radix-ui/react-dialog";
import { Scan, X, AlertCircle } from "lucide-react";
import { metric } from "./api";
// Backend field keys are snake_case. CSS capitalisation would print "Adamm",
// "Mri" and "Cuda", so labels are built here in sentence case instead.
const fieldWords: Record<string, string> = {
  adamm: "AdaMM",
  api: "API",
  cpu: "CPU",
  ct: "CT",
  cuda: "CUDA",
  doi: "DOI",
  gpu: "GPU",
  id: "ID",
  ids: "IDs",
  mri: "MRI",
  msd: "MSD",
  nifti: "NIfTI",
  pet: "PET",
  sha256: "SHA-256",
  url: "URL",
};
export function fieldLabel(key: string) {
  const label = key
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((w) => fieldWords[w.toLowerCase()] ?? w.toLowerCase())
    .join(" ")
    .replace("PET CT", "PET/CT");
  return label ? label[0].toUpperCase() + label.slice(1) : key;
}
export function Brand() {
  return (
    <Link className="brand" to="/" aria-label="OncoScope home">
      <span className="brand-mark">
        <Scan size={27} />
        <i />
      </span>
      <span>
        oncoscope<span className="brand-3d">3D</span>
      </span>
    </Link>
  );
}
export function State({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <Scan size={30} />
      <h3>{title}</h3>
      {children && <div>{children}</div>}
    </div>
  );
}
export function ErrorBox({
  error,
  retry,
}: {
  error: unknown;
  retry?: () => void;
}) {
  const message = error instanceof Error ? error.message : String(error);
  const technical = /[A-Z]:\\|scripts\/|docs\/|\.py\b|\/data\//.test(message);
  return (
    <div className="error" role="alert">
      <AlertCircle size={18} />
      <span>
        {technical ? (
          <>
            <strong>The requested operation is unavailable.</strong>
            <p>Check the selected files and available research capabilities.</p>
            <details className="diagnostic">
              <summary>Technical diagnostic</summary>
              {message}
            </details>
          </>
        ) : (
          message
        )}
      </span>
      {retry && <button onClick={retry}>Retry</button>}
    </div>
  );
}
export function Status({ value }: { value: string }) {
  return (
    <span className={`status ${value}`}>{value.replaceAll("_", " ")}</span>
  );
}
export function Heading({
  eyebrow,
  title,
  children,
  action,
}: {
  eyebrow: string;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="page-heading">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        {children && <p>{children}</p>}
      </div>
      {action}
    </div>
  );
}
export function DataView({ data }: { data: unknown }) {
  if (data === null || data === undefined || typeof data !== "object")
    return <span>{metric(data)}</span>;
  if (Array.isArray(data)) {
    if (!data.length) return <p className="muted">No records supplied.</p>;
    if (data.every((x) => x && typeof x === "object" && !Array.isArray(x))) {
      const keys = [...new Set(data.flatMap((x) => Object.keys(x)))];
      return (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                {keys.map((k) => (
                  <th key={k}>{fieldLabel(k)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.map((row, i) => (
                <tr key={i}>
                  {keys.map((k) => (
                    <td key={k}>
                      {typeof row[k] === "object" && row[k] !== null ? (
                        <details>
                          <summary>Inspect</summary>
                          <DataView data={row[k]} />
                        </details>
                      ) : (
                        metric(row[k])
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }
    return (
      <div className="data-list">
        {data.map((v, i) => (
          <DataView key={i} data={v} />
        ))}
      </div>
    );
  }
  return (
    <dl className="data-grid">
      {Object.entries(data).map(([k, v]) => (
        <div key={k}>
          <dt>{fieldLabel(k)}</dt>
          <dd>
            {typeof v === "object" && v !== null ? (
              <details open={Array.isArray(v) && v.length < 8}>
                <summary>
                  {Array.isArray(v) ? `${v.length} records` : "Inspect details"}
                </summary>
                <DataView data={v} />
              </details>
            ) : (
              metric(v)
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}
export function Confirm({
  trigger,
  title,
  children,
  onConfirm,
}: {
  trigger: ReactNode;
  title: string;
  children: ReactNode;
  onConfirm: () => void;
}) {
  return (
    <Dialog.Root>
      <Dialog.Trigger asChild>{trigger}</Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="modal-overlay" />
        <Dialog.Content className="modal">
          <Dialog.Title>{title}</Dialog.Title>
          <Dialog.Description>{children}</Dialog.Description>
          <div className="actions">
            <Dialog.Close asChild>
              <button>Keep study</button>
            </Dialog.Close>
            <Dialog.Close asChild>
              <button className="danger" onClick={onConfirm}>
                Delete study
              </button>
            </Dialog.Close>
          </div>
          <Dialog.Close className="close" aria-label="Close">
            <X size={18} />
          </Dialog.Close>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
export function AssetSlot({ name, label }: { name: string; label: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <div
      className={`asset-slot ${name}`}
      role="img"
      aria-label={`${label}${failed ? ". PNG space reserved." : ""}`}
    >
      <span className="asset-cross a" />
      <span className="asset-cross b" />
      {!failed && (
        <img
          className="reserved-image"
          src={`/assets/${name}.png`}
          alt={label}
          onError={() => setFailed(true)}
        />
      )}
      <div>
        <Scan size={30} />
        <span>{label}</span>
        <small>PNG SPACE RESERVED · {name}.png</small>
      </div>
    </div>
  );
}
