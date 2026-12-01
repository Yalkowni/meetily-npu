import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';

type Mode = 'hold' | 'toggle';
type Injection = 'paste' | 'type';
type OverlayPosition = 'top' | 'bottom';

interface DictationSettingsValue {
  enabled: boolean;
  hotkey: string;
  mode: Mode;
  injection: Injection;
  restoreClipboard: boolean;
  restoreDelayMs: number;
  trailingSpace: boolean;
  minDurationMs: number;
  keepMicOpen: boolean;
  inputDevice: string | null;
  overlay: boolean;
  overlayPosition: OverlayPosition;
}

interface DictationStatus {
  supported: boolean;
  state: 'off' | 'idle' | 'listening' | 'transcribing';
  hotkeys: { id: string; label: string }[];
  startAtLogin: boolean;
  last: { audioMs: number; latencyMs: number; text: string } | null;
  lastError: string | null;
}

interface AudioDevice {
  name: string;
  device_type: string;
}

const STATE_LABELS: Record<DictationStatus['state'], string> = {
  off: 'Off',
  idle: 'Ready',
  listening: 'Listening…',
  transcribing: 'Transcribing…',
};

function Switch({ checked, onChange, disabled }: { checked: boolean; onChange: () => void; disabled?: boolean }) {
  return (
    <button
      onClick={onChange}
      disabled={disabled}
      role="switch"
      aria-checked={checked}
      className={`relative inline-flex h-6 w-11 flex-shrink-0 rounded-full transition-colors ${
        checked ? 'bg-blue-600' : 'bg-gray-300'
      } ${disabled ? 'opacity-60 cursor-wait' : ''}`}
    >
      <span
        className={`inline-block h-5 w-5 transform rounded-full bg-white shadow mt-0.5 transition-transform ${
          checked ? 'translate-x-5' : 'translate-x-0.5'
        }`}
      />
    </button>
  );
}

function Row({ title, description, children }: { title: string; description?: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between py-3 border-t border-gray-100 first:border-t-0">
      <div className="pr-4">
        <p className="text-sm font-medium text-gray-900">{title}</p>
        {description && <p className="text-xs text-gray-500">{description}</p>}
      </div>
      {children}
    </div>
  );
}

const selectClass = 'rounded-md border border-gray-300 bg-white px-2 py-1 text-sm';

// Hold-to-dictate: a global hotkey that types speech into any app, using the local Parakeet model.
export function DictationSettings() {
  const [settings, setSettings] = useState<DictationSettingsValue | null>(null);
  const [status, setStatus] = useState<DictationStatus | null>(null);
  const [microphones, setMicrophones] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [scratch, setScratch] = useState('');

  const refreshStatus = useCallback(async () => {
    try {
      setStatus(await invoke<DictationStatus>('dictation_get_status'));
    } catch (err) {
      console.error('Failed to get dictation status:', err);
    }
  }, []);

  useEffect(() => {
    invoke<DictationSettingsValue>('dictation_get_settings').then(setSettings).catch(console.error);
    invoke<AudioDevice[]>('get_audio_devices')
      .then(devices => setMicrophones(devices.filter(d => d.device_type === 'Input').map(d => d.name)))
      .catch(() => setMicrophones([]));
    refreshStatus();
    const unlisten = listen('dictation-status-changed', () => refreshStatus());
    return () => {
      unlisten.then(fn => fn());
    };
  }, [refreshStatus]);

  if (!settings || !status) return null;

  if (!status.supported) {
    return (
      <div className="rounded-lg border border-gray-200 bg-white p-4 text-sm text-gray-600">
        Dictation is currently available on Windows only.
      </div>
    );
  }

  const save = async (next: DictationSettingsValue, message?: string) => {
    setBusy(true);
    try {
      setStatus(await invoke<DictationStatus>('dictation_set_settings', { settings: next }));
      setSettings(next);
      if (message) toast.success(message, { duration: 2500 });
    } catch (err) {
      toast.error('Could not update dictation', {
        description: err instanceof Error ? err.message : String(err),
        duration: 5000,
      });
    } finally {
      setBusy(false);
    }
  };

  const update = <K extends keyof DictationSettingsValue>(key: K, value: DictationSettingsValue[K]) =>
    save({ ...settings, [key]: value });

  const keyLabel = status.hotkeys.find(k => k.id === settings.hotkey)?.label ?? settings.hotkey;

  const toggleStartAtLogin = async () => {
    try {
      setStatus(await invoke<DictationStatus>('dictation_set_start_at_login', { enabled: !status.startAtLogin }));
    } catch (err) {
      toast.error('Could not change start at sign-in', {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  };

  return (
    <div className="space-y-6 mt-6">
      <div className="rounded-lg border border-gray-200 bg-white p-4">
        <div className="flex items-center justify-between">
          <div className="pr-4">
            <h4 className="text-sm font-semibold text-gray-900">Hold-to-dictate</h4>
            <p className="text-xs text-gray-500">
              Hold {settings.enabled ? <span className="font-medium">{keyLabel}</span> : 'a key'} in any app, speak,
              and release: your words are typed where the cursor is. Runs on this device with the same speech model
              as meeting transcription (on the Intel NPU when available).
            </p>
          </div>
          <Switch
            checked={settings.enabled}
            disabled={busy}
            onChange={() => save({ ...settings, enabled: !settings.enabled }, settings.enabled ? 'Dictation off' : `Dictation on: hold ${keyLabel}`)}
          />
        </div>
        {settings.enabled && (
          <div className="mt-3 rounded-md bg-gray-50 px-3 py-2 text-xs text-gray-700">
            Status: <span className="font-medium">{STATE_LABELS[status.state]}</span>
            {status.last && (
              <>
                {' '}· last: {(status.last.audioMs / 1000).toFixed(1)} s of speech, text inserted{' '}
                {status.last.latencyMs} ms after release
              </>
            )}
            {status.lastError && <p className="text-amber-700 mt-1">{status.lastError}</p>}
          </div>
        )}
        {settings.enabled && (
          <textarea
            value={scratch}
            onChange={e => setScratch(e.target.value)}
            placeholder={`Try it: click here, hold ${keyLabel} and speak.`}
            className="mt-3 w-full rounded-md border border-gray-300 p-2 text-sm"
            rows={2}
          />
        )}
      </div>

      <div className="rounded-lg border border-gray-200 bg-white px-4 py-1">
        <Row title="Key" description="Close other dictation apps that use the same key.">
          <select className={selectClass} value={settings.hotkey} disabled={busy} onChange={e => update('hotkey', e.target.value)}>
            {status.hotkeys.map(k => (
              <option key={k.id} value={k.id}>{k.label}</option>
            ))}
          </select>
        </Row>
        <Row title="Mode" description="Hold: record while the key is down. Toggle: press to start, press again to stop.">
          <select className={selectClass} value={settings.mode} disabled={busy} onChange={e => update('mode', e.target.value as Mode)}>
            <option value="hold">Hold to talk</option>
            <option value="toggle">Press to start / stop</option>
          </select>
        </Row>
        <Row title="Microphone">
          <select
            className={`${selectClass} max-w-[16rem]`}
            value={settings.inputDevice ?? ''}
            disabled={busy}
            onChange={e => update('inputDevice', e.target.value || null)}
          >
            <option value="">Windows default</option>
            {microphones.map(name => (
              <option key={name} value={name}>{name}</option>
            ))}
          </select>
        </Row>
        <Row title="Insert text by" description="Pasting is fastest. Typing never touches the clipboard but is slower for long text.">
          <select className={selectClass} value={settings.injection} disabled={busy} onChange={e => update('injection', e.target.value as Injection)}>
            <option value="paste">Pasting</option>
            <option value="type">Typing</option>
          </select>
        </Row>
        {settings.injection === 'paste' && (
          <Row title="Restore clipboard" description="Put your previous clipboard text back after pasting.">
            <Switch checked={settings.restoreClipboard} disabled={busy} onChange={() => update('restoreClipboard', !settings.restoreClipboard)} />
          </Row>
        )}
        <Row title="Add a space after each dictation">
          <Switch checked={settings.trailingSpace} disabled={busy} onChange={() => update('trailingSpace', !settings.trailingSpace)} />
        </Row>
        <Row
          title="Keep microphone ready"
          description="Starts instantly and keeps the first syllable, but Windows shows the microphone as in use while Meetily runs."
        >
          <Switch checked={settings.keepMicOpen} disabled={busy} onChange={() => update('keepMicOpen', !settings.keepMicOpen)} />
        </Row>
        <Row title="Show indicator" description="A small pill on screen while listening and transcribing.">
          <div className="flex items-center gap-3">
            {settings.overlay && (
              <select
                className={selectClass}
                value={settings.overlayPosition}
                disabled={busy}
                onChange={e => update('overlayPosition', e.target.value as OverlayPosition)}
              >
                <option value="top">Top</option>
                <option value="bottom">Bottom</option>
              </select>
            )}
            <Switch checked={settings.overlay} disabled={busy} onChange={() => update('overlay', !settings.overlay)} />
          </div>
        </Row>
        <Row title="Start Meetily when I sign in" description="Opens in the tray so dictation is always available.">
          <Switch checked={status.startAtLogin} onChange={toggleStartAtLogin} />
        </Row>
      </div>
    </div>
  );
}
