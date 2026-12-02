import { useEffect, useRef, type ReactNode } from 'react';
import { X } from 'lucide-react';

export function Modal({ title, children, close, lang, closeLabel = 'Close dialog' }: { title: string; children: ReactNode; close: () => void; lang?: string; closeLabel?: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog className="studio-dialog" ref={dialog} onClose={close} aria-label={title} lang={lang} onClick={(event) => {
    if (event.currentTarget === event.target) close();
  }}>
    <div className="dialog-content">
      <div className="dialog-header"><h2>{title}</h2><button className="icon-button" type="button" title={closeLabel} aria-label={closeLabel} onClick={close}><X size={18} /></button></div>
      {children}
    </div>
  </dialog>;
}
