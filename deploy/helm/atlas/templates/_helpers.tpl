{{/* Common labels for every object. */}}
{{- define "atlas.labels" -}}
app.kubernetes.io/part-of: atlas
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end -}}

{{/* Selector labels for one component: include "atlas.selector" (dict "name" "api") */}}
{{- define "atlas.selector" -}}
app.kubernetes.io/name: atlas
app.kubernetes.io/component: {{ .name }}
{{- end -}}

{{/* Full image reference: registry + name + tag. */}}
{{- define "atlas.image" -}}
{{ .root.Values.image.registry }}{{ .image }}:{{ .root.Values.image.tag }}
{{- end -}}
