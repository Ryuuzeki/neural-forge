import { useEffect, useMemo, useState } from 'react';
import {
  Background, BackgroundVariant, Controls, Handle, MarkerType, Position, ReactFlow,
  useUpdateNodeInternals,
  type Connection, type Edge, type Node, type NodeChangeset, type NodeProps,
} from '@xyflow/react';
import { ArrowDownToLine, ArrowUpFromLine, Boxes, GitBranch, Layers, Orbit, Zap } from 'lucide-react';
import { edgeId, ports } from './domain';
import { useWorkspace, type Draft } from './store';
import type { GraphEdge, Inspection, Point, Registry, Tensor } from './types';

export function tensorLabel(tensor: Tensor) {
  return tensor.shape.map((dimension) => dimension ?? 'B').join(' × ');
}

export function LayerIcon({ type, size = 16 }: { type: string; size?: number }) {
  if (type === 'Input') return <ArrowDownToLine size={size} />;
  if (type === 'Output') return <ArrowUpFromLine size={size} />;
  if (['Add', 'Concat', 'Split'].includes(type)) return <GitBranch size={size} />;
  if (['ReLU', 'LeakyReLU', 'GELU', 'Sigmoid', 'Tanh', 'Softmax', 'Dropout'].includes(type)) return <Zap size={size} />;
  return <Layers size={size} />;
}

type CanvasNode = Node<{
  operator: string;
  title: string;
  inputPorts: string[];
  outputPorts: string[];
  tensor?: Tensor;
  outputCount: number;
  problem: boolean;
}, 'layer'>;

function LayerNode({ id, data, selected }: NodeProps<CanvasNode>) {
  const refreshHandles = useUpdateNodeInternals();
  const handleKey = [...data.inputPorts, '|', ...data.outputPorts].join(',');
  useEffect(() => { refreshHandles(id); }, [handleKey, id, refreshHandles]);

  const hub = (names: string[], direction: 'input' | 'output') => names.map((port, index) => (
    <Handle
      id={port}
      key={port}
      type={direction === 'input' ? 'target' : 'source'}
      position={direction === 'input' ? Position.Top : Position.Bottom}
      style={{ left: `${(index + 1) * 100 / (names.length + 1)}%` }}
      title={`${direction === 'input' ? 'Input' : 'Output'} port ${port}`}
    />
  ));
  return (
    <div className={`layer-node${selected ? ' is-selected' : ''}${data.problem ? ' has-problem' : ''}`} data-operator={data.operator}>
      {hub(data.inputPorts, 'input')}
      <div className="layer-node-heading">
        <span className="layer-glyph"><LayerIcon type={data.operator} /></span>
        <div><strong>{data.title}</strong><span className="node-id">{id}</span></div>
      </div>
      <div className="layer-node-shape">
        <span>{data.tensor ? tensorLabel(data.tensor) : 'Shape pending'}</span>
        <span>{data.outputCount > 1 ? `${data.outputCount} outputs` : data.tensor?.dtype ?? ''}</span>
      </div>
      {hub(data.outputPorts, 'output')}
    </div>
  );
}

const nodeTypes = { layer: LayerNode };

type CanvasProps = {
  draft: Draft;
  selectedId: string | null;
  registry?: Registry;
  inspection?: Inspection;
  problemNodes: Set<string>;
  onConnect: (edge: GraphEdge) => void;
};

export function GraphCanvas({ draft, selectedId, registry, inspection, problemNodes, onConnect }: CanvasProps) {
  const select = useWorkspace((state) => state.select);
  const moveNodes = useWorkspace((state) => state.moveNodes);
  const [transient, setTransient] = useState<Record<string, Point>>({});
  const operators = useMemo(() => new Map(registry?.operators.map((operator) => [operator.name, operator])), [registry]);
  const inferred = useMemo(() => new Map(inspection?.nodes.map((node) => [node.id, node])), [inspection]);
  const nodes = useMemo<CanvasNode[]>(() => draft.graph.nodes.map((node, index) => {
    const operator = operators.get(node.type);
    const outputs = Object.values(inferred.get(node.id)?.outputs ?? {});
    return {
      id: node.id,
      type: 'layer',
      position: transient[node.id] ?? draft.positions[node.id] ?? { x: 0, y: index * 122 },
      selected: node.id === selectedId,
      ariaLabel: `${node.type} layer ${node.id}`,
      data: {
        operator: node.type,
        title: operator?.title ?? node.type,
        inputPorts: ports(node, operator, 'input'),
        outputPorts: ports(node, operator, 'output'),
        tensor: node.type === 'Output' ? inspection?.output : outputs[0],
        outputCount: outputs.length,
        problem: problemNodes.has(node.id),
      },
    };
  }), [draft.graph.nodes, draft.positions, inferred, inspection?.output, operators, problemNodes, selectedId, transient]);

  const edges = useMemo<Edge[]>(() => draft.graph.edges.map((edge, index) => ({
    id: `${edgeId(edge)}:${index}`,
    source: edge.from.node,
    sourceHandle: edge.from.port,
    target: edge.to.node,
    targetHandle: edge.to.port,
    type: 'smoothstep',
    selectable: false,
    focusable: false,
    markerEnd: { type: MarkerType.ArrowClosed, width: 12, height: 12, color: '#758797' },
    style: { stroke: '#758797', strokeWidth: 1.5 },
  })), [draft.graph.edges]);

  function onNodesChange(changes: NodeChangeset<CanvasNode>) {
    const staging: Record<string, Point> = {};
    const commit: Record<string, Point> = {};
    for (const change of changes.toArray()) {
      if (change.type === 'select' && change.selected) select(change.id);
      if (change.type === 'position' && change.position) {
        (change.dragging ? staging : commit)[change.id] = change.position;
      }
    }
    if (Object.keys(staging).length) setTransient((current) => ({ ...current, ...staging }));
    if (Object.keys(commit).length) {
      moveNodes(commit);
      setTransient((current) => Object.fromEntries(Object.entries(current).filter(([id]) => !(id in commit))));
    }
  }

  function connect(connection: Connection) {
    if (connection.sourceHandle && connection.targetHandle) {
      onConnect({
        from: { node: connection.source, port: connection.sourceHandle },
        to: { node: connection.target, port: connection.targetHandle },
      });
    }
  }

  return (
    <div className="graph-canvas" aria-label="Architecture graph">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onNodeClick={(_, node) => select(node.id)}
        onPaneClick={() => select(null)}
        onConnect={connect}
        nodesConnectable={Boolean(registry)}
        deleteKeyCode={null}
        multiSelectionKeyCode={null}
        minZoom={0.12}
        maxZoom={2}
        fitView
        fitViewOptions={{ padding: 0.14, maxZoom: 1.1 }}
        className="dark"
        proOptions={{ hideAttribution: false }}
      >
        <Background variant={BackgroundVariant.Dots} color="#343c49" gap={21} size={1.1} />
        <Controls position="bottom-left" showInteractive={false} aria-label="Graph zoom controls" />
      </ReactFlow>
      <span className="canvas-caption"><Orbit size={14} /> NFIR {draft.graph.schema_version}</span>
      {nodes.length === 0 && <div className="canvas-empty"><Boxes size={30} /><strong>Empty architecture</strong><span>Choose a layer from the library to begin.</span></div>}
    </div>
  );
}
