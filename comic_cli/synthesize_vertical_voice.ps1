param([Parameter(Mandatory=$true)][string]$Beats, [Parameter(Mandatory=$true)][string]$Output, [string]$Voice='Microsoft Zira Desktop', [int]$Rate=-1)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
Add-Type -ReferencedAssemblies ([System.Speech.Synthesis.SpeechSynthesizer].Assembly.Location) -TypeDefinition @"
using System;
using System.Speech.Synthesis;
using System.Text;
using System.Globalization;
public static class VerticalLocalVoice {
 public static string Render(string text,string path,string voice,int rate) {
  var marks=new StringBuilder();
  using(var synth=new SpeechSynthesizer()) {
   synth.SelectVoice(voice); synth.Rate=rate;
   synth.SpeakProgress += (sender,e) => { marks.Append("{\"start_s\":").Append(e.AudioPosition.TotalSeconds.ToString(CultureInfo.InvariantCulture)).Append(",\"character\":").Append(e.CharacterPosition).Append(",\"length\":").Append(e.CharacterCount).Append("},"); };
   synth.SetOutputToWaveFile(path, new System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, System.Speech.AudioFormat.AudioBitsPerSample.Sixteen, System.Speech.AudioFormat.AudioChannel.Mono)); synth.Speak(text); synth.SetOutputToNull();
  }
  return "["+marks.ToString().TrimEnd(',')+"]";
 }
}
"@
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$verticalBeats=Get-Content -Raw -LiteralPath $Beats | ConvertFrom-Json
$verticalIndex=0
foreach($verticalBeat in $verticalBeats) {
 $verticalIndex++
 $verticalPath=Join-Path $Output ($verticalIndex.ToString('00')+'.wav')
 $verticalMarks=[VerticalLocalVoice]::Render($verticalBeat.narration,$verticalPath,$Voice,$Rate)
 [IO.File]::WriteAllText([IO.Path]::ChangeExtension($verticalPath,'json'),$verticalMarks)
}
