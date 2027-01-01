# 在 ~/.bashrc 中 source；供 ssh2 与 ai-infra-dev（基于 argcomplete）补全。
_ssh_host_complete() {
    local current=${COMP_WORDS[COMP_CWORD]} prefix= host line alias
    local config=${1:-"$HOME/.ssh/config"} words=()
    COMPREPLY=()
    [[ $current != -* && -r $config ]] || return 0
    if [[ $current == *@* ]]; then
        prefix=${current%@*}@
        current=${current##*@}
    fi
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        line=${line%%#*}
        if [[ $line =~ ^[[:space:]]*[Hh][Oo][Ss][Tt]([[:space:]]*=[[:space:]]*|[[:space:]]+)(.*)$ ]]; then
            read -r -a words <<< "${BASH_REMATCH[2]}"
            for alias in "${words[@]}"; do
                alias=${alias#\"}; alias=${alias%\"}
                alias=${alias#\'}; alias=${alias%\'}
                [[ $alias =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.:-]*$ ]] || continue
                [[ $alias == "$current"* ]] || continue
                host=$prefix$alias
                [[ " ${COMPREPLY[*]} " == *" $host "* ]] || COMPREPLY+=("$host")
            done
        fi
    done < "$config"
    return 0
}

_ssh2_complete() {
    _ssh_host_complete
    local current=${COMP_WORDS[COMP_CWORD]}
    if [[ $current != *@* && jiangyinzuo@ == "$current"* ]]; then
        COMPREPLY+=(jiangyinzuo@)
        compopt -o nospace 2>/dev/null || true
    fi
}
complete -F _ssh2_complete ssh2

_repo_completion_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

_ai_infra_dev_argcomplete() {
    local level=$1 target_root=$2 IFS=$'\013' SUPPRESS_SPACE=0
    if compopt +o nospace 2>/dev/null; then
        SUPPRESS_SPACE=1
    fi
    COMPREPLY=($(IFS="$IFS" \
        COMP_LINE="$COMP_LINE" \
        COMP_POINT="$COMP_POINT" \
        COMP_TYPE="${COMP_TYPE:-9}" \
        _ARGCOMPLETE="$level" \
        _ARGCOMPLETE_SHELL="bash" \
        _ARGCOMPLETE_SUPPRESS_SPACE="$SUPPRESS_SPACE" \
        _ARGCOMPLETE_COMP_WORDBREAKS="${COMP_WORDBREAKS:-}" \
        _AI_INFRA_DEV_COMPLETE_ROOT="$target_root" \
        python3 "$_repo_completion_dir" 8>&1 9>&2 1>/dev/null 2>&1 </dev/null))
    if [[ $? != 0 ]]; then
        unset COMPREPLY
    elif [[ $SUPPRESS_SPACE == 1 && ${#COMPREPLY[@]} -eq 1 && "${COMPREPLY[0]}" =~ [=/:]$ ]]; then
        compopt -o nospace 2>/dev/null || true
    fi
}

_ai_infra_dev_complete() {
    _ai_infra_dev_argcomplete 1 "$_repo_completion_dir"
}

_cli_python_complete() {
    local target=${COMP_WORDS[1]:-}
    target=${target%/}
    local directory=${target%/*}
    [[ $target == */* && $directory != . ]] || directory=$PWD
    local root_cli_directory=$target
    [[ ${target##*/} != __main__.py ]] || root_cli_directory=$directory
    [[ $root_cli_directory != . ]] || root_cli_directory=$PWD
    local expanded_root=$root_cli_directory
    [[ $expanded_root != '~/'* ]] || expanded_root=$HOME/${expanded_root:2}
    if ((COMP_CWORD > 1)) && [[ ${expanded_root##*/} == ai-infra-dev || $expanded_root -ef "$_repo_completion_dir" || -f "$expanded_root/ai_infra_dev/cli.py" ]]; then
        local complete_root=$expanded_root
        [[ $target != . ]] || complete_root=.
        _ai_infra_dev_argcomplete 2 "$complete_root"
        return
    fi
    if [[ -n ${_cli_python_original_function:-} ]]; then
        "$_cli_python_original_function" "$@"
    elif ((${#_cli_python_original_args[@]})); then
        mapfile -t COMPREPLY < <(compgen "${_cli_python_original_args[@]}" -- "${COMP_WORDS[COMP_CWORD]}")
    else
        mapfile -t COMPREPLY < <(compgen -f -- "${COMP_WORDS[COMP_CWORD]}")
        compopt -o filenames 2>/dev/null || true
    fi
}

complete -o nospace -o default -o bashdefault -F _ai_infra_dev_complete ./__main__.py "$_repo_completion_dir/__main__.py"

# 保留已加载的 Python 补全函数及其选项；其他脚本仍交给原补全处理。
_cli_python_spec=$(complete -p python3 2>/dev/null) || _cli_python_spec=
if [[ $_cli_python_spec != *' -F _cli_python_complete '* ]]; then
    _cli_python_original_function=
    _cli_python_original_args=()
    if [[ $_cli_python_spec =~ ' -F '([^[:space:]]+) ]]; then
        _cli_python_original_function=${BASH_REMATCH[1]}
        eval "${_cli_python_spec/ -F $_cli_python_original_function / -F _cli_python_complete }"
    elif [[ -z $_cli_python_spec ]]; then
        complete -o default -F _cli_python_complete python3
    else
        _cli_capture_python_spec() {
            _cli_python_original_args=("${@:1:$#-1}")
        }
        eval "${_cli_python_spec/#complete /_cli_capture_python_spec }"
        unset -f _cli_capture_python_spec
        complete -o default -F _cli_python_complete python3
    fi
fi
