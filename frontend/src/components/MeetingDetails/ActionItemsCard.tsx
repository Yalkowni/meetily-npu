"use client";

import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import { CheckSquare, ClipboardCopy, Mail, ChevronDown, ChevronRight } from 'lucide-react';

interface ActionItem {
  id: string;
  text: string;
  owner: string | null;
  due: string | null;
  done: boolean;
}

interface ActionItemsCardProps {
  meetingId: string;
  /** Changes when the summary is regenerated or saved, to re-read the items. */
  refreshKey: string;
}

// Checklist of the action items found in the meeting summary, with copy and follow-up email.
export function ActionItemsCard({ meetingId, refreshKey }: ActionItemsCardProps) {
  const [items, setItems] = useState<ActionItem[]>([]);
  const [open, setOpen] = useState(true);

  const load = useCallback(() => {
    invoke<ActionItem[]>('action_items_get', { meetingId })
      .then(setItems)
      .catch(err => {
        console.error('Failed to load action items:', err);
        setItems([]);
      });
  }, [meetingId]);

  useEffect(() => {
    load();
  }, [load, refreshKey]);

  if (items.length === 0) return null;

  const toggle = async (item: ActionItem) => {
    setItems(current => current.map(i => (i.id === item.id ? { ...i, done: !i.done } : i)));
    try {
      await invoke('action_items_set_done', { id: item.id, done: !item.done });
    } catch (err) {
      toast.error('Could not update the action item', { description: String(err) });
      load();
    }
  };

  const describe = (item: ActionItem) =>
    `${item.owner ? `${item.owner}: ` : ''}${item.text}${item.due ? ` (by ${item.due})` : ''}`;

  const copyChecklist = async () => {
    const text = items.map(i => `- [${i.done ? 'x' : ' '}] ${describe(i)}`).join('\n');
    await navigator.clipboard.writeText(text);
    toast.success('Checklist copied', { description: 'Paste it into Outlook, Teams, Notion or any to-do app.' });
  };

  const copyEmail = async () => {
    try {
      const email = await invoke<string>('action_items_follow_up_email', { meetingId });
      await navigator.clipboard.writeText(email);
      toast.success('Follow-up email copied', { description: 'Paste it into a new email.' });
    } catch (err) {
      toast.error('Could not build the email', { description: String(err) });
    }
  };

  const remaining = items.filter(i => !i.done).length;

  return (
    <div className="mb-6 rounded-lg border border-gray-200 bg-gray-50">
      <div className="flex items-center justify-between px-4 py-2">
        <button onClick={() => setOpen(!open)} className="flex items-center gap-2 text-sm font-semibold text-gray-900">
          {open ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
          <CheckSquare className="w-4 h-4 text-blue-600" />
          Action items
          <span className="text-xs font-normal text-gray-500">
            {remaining === 0 ? 'all done' : `${remaining} of ${items.length} open`}
          </span>
        </button>
        <div className="flex items-center gap-1">
          <button onClick={copyChecklist} title="Copy as a checklist" className="flex items-center gap-1 rounded px-2 py-1 text-xs text-gray-700 hover:bg-gray-200">
            <ClipboardCopy className="w-3.5 h-3.5" /> Copy
          </button>
          <button onClick={copyEmail} title="Copy a follow-up email with the recap and action items" className="flex items-center gap-1 rounded px-2 py-1 text-xs text-gray-700 hover:bg-gray-200">
            <Mail className="w-3.5 h-3.5" /> Follow-up email
          </button>
        </div>
      </div>
      {open && (
        <ul className="px-4 pb-3 space-y-1.5">
          {items.map(item => (
            <li key={item.id} className="flex items-start gap-2 text-sm">
              <input type="checkbox" className="mt-1" checked={item.done} onChange={() => toggle(item)} />
              <span className={item.done ? 'text-gray-400 line-through' : 'text-gray-800'}>
                {item.owner && <span className="font-medium">{item.owner}: </span>}
                {item.text}
                {item.due && <span className="ml-1 text-xs rounded bg-amber-100 text-amber-800 px-1.5 py-0.5">by {item.due}</span>}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
