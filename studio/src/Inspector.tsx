import { useState, type FormEvent } from 'react';
import { ArrowRight, Check, Link2Off, SlidersHorizontal, Trash2 } from 'lucide-react';
import { edgeId, ports, resolveField } from './domain';
import { LayerIcon, tensorLabel } from './GraphCanvas';
import { useWorkspace } from './store';
import type { FieldSchema, Graph, GraphNode, Inspection, Json, Registry, Tensor } from './types';

const number = new Intl.NumberFormat('en-US');

function AttributeField({ name, schema, value, required, update }: {
  name: string;
  schema: FieldSchema;
  value: Json | undefined;
  required: boolean;
  update: (value: Json) => void;
}) {
  const storage = value === undefined ? '' : JSON.stringify(value);
  const [text, setText] = useState(storage);
  const [error, setError] = useState('');
  const variants = schema.enum ?? (schema.type === 'boolean' ? [true, false] : undefined);
  const dirty = storage !== text;
  const label = schema.title ?? name.replaceAll('_', ' ');
  const hasConstant = schema.const !== undefined;

  function submit(event: FormEvent) {
    event.preventDefault();
    try {
      const parsed = JSON.parse(text) as Json;
      if (schema.type === 'integer' && !Number.isSafeInteger(parsed)) throw new Error();
      if (schema.type === 'number' && (typeof parsed !== 'number' || !Number.isFinite(parsed))) throw new Error();
      if (schema.type === 'array' && !Array.isArray(parsed)) throw new Error();
      update(parsed);
      setError('');
    } catch {
      setError(schema.type === 'integer' ? 'Enter a whole number.' : 'Enter a value in JSON format.');
    }
  }

  return (
    <form className="attr-field" onSubmit={submit}>
      <label htmlFor={`attribute-${name}`}>{label}{required && <span className="required" aria-label="required"> *</span>}</label>
      <div className="field-input">
        {variants ? <select id={`attribute-${name}`} value={text} aria-invalid={Boolean(error)} onChange={(event) => setText(event.target.value)}>
          <option value="" disabled>{required ? 'Required' : 'Select a value'}</option>
          {variants.map((variant) => <option key={JSON.stringify(variant)} value={JSON.stringify(variant)}>{String(variant)}</option>)}
        </select> : <input id={`attribute-${name}`} value={hasConstant ? JSON.stringify(schema.const) : text}
          readOnly={hasConstant} placeholder={required ? 'Required' : 'Unset'} aria-invalid={Boolean(error)}
          onChange={(event) => setText(event.target.value)} onKeyDown={(event) => {
            if (event.key === 'Escape') { setText(storage); setError(''); }
          }} />}
        {dirty && <button className="icon-button attr-apply" type="submit" aria-label={`Apply ${label}`} title={`Apply ${label}`}><Check size={16} /></button>}
      </div>
      {error && <span className="field-error" role="alert">{error}</span>}
    </form>
  );
}

function TensorRow({ port, tensor }: { port: string; tensor?: Tensor }) {
  return <li><span>{port}</span><strong>{tensor ? tensorLabel(tensor) : 'Awaiting validation'}</strong><small>{tensor?.dtype}</small></li>;
}

export function Inspector({ graph, selected, registry, inspection }: {
  graph?: Graph;
  selected?: GraphNode;
  registry?: Registry;
  inspection?: Inspection;
}) {
  const removeNode = useWorkspace((state) => state.removeNode);
  const changeNode = useWorkspace((state) => state.changeNode);
  const disconnect = useWorkspace((state) => state.disconnect);
  const operator = registry?.operators.find(({ name }) => name === selected?.type);
  const inferred = inspection?.nodes.find(({ id }) => id === selected?.id);

  function setAttribute(name: string, value: Json) {
    if (!selected || !graph) return;
    const next = { ...selected, attrs: { ...selected.attrs, [name]: value } };
    const invalid = graph.edges.filter((edge) =>
      (edge.from.node === selected.id && !ports(next, operator, 'output').includes(edge.from.port)) ||
      (edge.to.node === selected.id && !ports(next, operator, 'input').includes(edge.to.port)),
    );
    if (invalid.length && !window.confirm(`Changing ${name} removes ${invalid.length} connected port${invalid.length === 1 ? '' : 's'}. Continue?`)) return;
    changeNode(next, invalid.map(edgeId));
  }

  const outgoing = selected && graph ? graph.edges.filter(({ from, to }) => from.node === selected.id || to.node === selected.id) : [];
  const outputPorts = selected?.type === 'Output' ? ['result'] : selected ? ports(selected, operator, 'output') : [];
  const fields = Object.entries(operator?.attrs_schema.properties ?? {});

  return (
    <aside className="panel inspector" aria-label="Layer inspector">
      <h2 className="panel-heading"><SlidersHorizontal size={17} /> Inspector</h2>
      {selected ? <>
        <div className="selection-header">
          <span className="selection-glyph"><LayerIcon type={selected.type} size={22} /></span>
          <div className="selection-text"><h3>{operator?.title ?? selected.type}</h3><span>{selected.id}</span></div>
          <button className="icon-button danger-button" type="button" aria-label={`Delete layer ${selected.id}`} title="Delete layer" onClick={() => removeNode(selected.id)}><Trash2 size={17} /></button>
        </div>
        <section className="inspect-section" aria-labelledby="attributes-heading">
          <h3 id="attributes-heading">Attributes</h3>
          {registry && fields.length ? fields.map(([name, schema]) => <AttributeField
            key={`${selected.id}:${name}:${JSON.stringify(selected.attrs[name])}`}
            name={name} schema={resolveField(schema, registry)} value={selected.attrs[name]}
            required={operator?.attrs_schema.required?.includes(name) ?? false}
            update={(value) => setAttribute(name, value)}
          />) : <p className="muted">{registry ? 'No configurable attributes.' : 'Reconnect to load attribute definitions.'}</p>}
        </section>
        <section className="inspect-section" aria-labelledby="tensors-heading">
          <h3 id="tensors-heading">Output tensors</h3>
          {outputPorts.length ? <ul className="tensors">{outputPorts.map((port) => <TensorRow
            key={port} port={port} tensor={selected.type === 'Output' ? inspection?.output : inferred?.outputs[port]}
          />)}</ul> : <p className="muted">No output ports.</p>}
          {inferred && <div className="parameter-row"><span>Parameters</span><strong>{number.format(inferred.parameter_count)}</strong></div>}
        </section>
        <section className="inspect-section" aria-labelledby="connections-heading">
          <h3 id="connections-heading">Connections</h3>
          {outgoing.length ? <ul className="connection-list">{outgoing.map((edge, index) => <li key={`${edgeId(edge)}:${index}`}>
            <span>{edge.from.node}:{edge.from.port} <ArrowRight size={11} /> {edge.to.node}:{edge.to.port}</span>
            <button className="icon-button" type="button" onClick={() => disconnect(edgeId(edge))} title="Disconnect ports" aria-label={`Disconnect ${edge.from.node}:${edge.from.port} from ${edge.to.node}:${edge.to.port}`}><Link2Off size={14} /></button>
          </li>)}</ul> : <p className="muted">No connections yet.</p>}
        </section>
      </> : <p className="panel-empty">Select a layer to inspect its attributes, tensor shapes, and connections.</p>}
    </aside>
  );
}
