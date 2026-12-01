"use client";

import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';

interface MeetingSpeaker {
  label: string;
  lines: number;
  hasVoiceprint: boolean;
}

interface RenameSpeakerDialogProps {
  meetingId: string;
  speaker: string | null;
  onClose: () => void;
  onRenamed: () => void;
}

// Rename "Speaker 2" (or a wrong name) throughout a meeting, optionally remembering the voice so
// future recordings label this person automatically.
export function RenameSpeakerDialog({ meetingId, speaker, onClose, onRenamed }: RenameSpeakerDialogProps) {
  const [name, setName] = useState('');
  const [remember, setRemember] = useState(true);
  const [info, setInfo] = useState<MeetingSpeaker | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!speaker) return;
    setName(/^Speaker \d+$/.test(speaker) ? '' : speaker);
    setRemember(true);
    invoke<MeetingSpeaker[]>('speakers_list', { meetingId })
      .then(list => setInfo(list.find(s => s.label === speaker) ?? null))
      .catch(() => setInfo(null));
  }, [speaker, meetingId]);

  const save = async () => {
    if (!speaker || !name.trim()) return;
    setSaving(true);
    try {
      const lines = await invoke<number>('speakers_rename', {
        meetingId,
        from: speaker,
        to: name.trim(),
        remember: remember && !!info?.hasVoiceprint,
      });
      toast.success(`Renamed ${speaker} to ${name.trim()}`, {
        description: `${lines} transcript line${lines === 1 ? '' : 's'} updated${remember && info?.hasVoiceprint ? '; voice remembered for future meetings' : ''}.`,
      });
      onRenamed();
      onClose();
    } catch (err) {
      toast.error('Could not rename the speaker', { description: String(err) });
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={!!speaker} onOpenChange={open => !open && onClose()}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>Rename {speaker}</DialogTitle>
          <DialogDescription>
            Changes every line from {speaker} in this meeting{info ? ` (${info.lines} lines)` : ''}.
          </DialogDescription>
        </DialogHeader>
        <Input
          autoFocus
          placeholder="Name, e.g. Priya"
          value={name}
          maxLength={60}
          onChange={e => setName(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && save()}
        />
        {info?.hasVoiceprint ? (
          <label className="flex items-start gap-2 text-sm text-gray-700 cursor-pointer">
            <input type="checkbox" className="mt-1" checked={remember} onChange={e => setRemember(e.target.checked)} />
            <span>
              Remember this voice
              <span className="block text-xs text-gray-500">
                Future recordings will label this person by name. The voiceprint stays on this computer.
              </span>
            </span>
          </label>
        ) : (
          <p className="text-xs text-gray-500">
            This meeting has no saved voiceprint for this speaker (recorded before speaker naming existed), so only
            the transcript is renamed.
          </p>
        )}
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={saving}>Cancel</Button>
          <Button onClick={save} disabled={saving || !name.trim()}>Rename</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
