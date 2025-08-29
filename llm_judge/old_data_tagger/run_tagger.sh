# LLM标签分析器运行脚本

# 设置默认参数（可被环境变量或命令行覆盖）
INPUT_FILE="../data/filtered_data/valid_data_20250805_164357.jsonl"
OUTPUT_DIR="../logs/tag_log"
MAX_SAMPLES=500
MAX_CONCURRENCY=3
# 从环境读取，未设置时为 EMPTY；请在外部 export API_KEY
API_KEY="${API_KEY:-EMPTY}"
# 允许通过环境变量覆盖 BASE_URL 和 MODEL_NAME
BASE_URL="${BASE_URL:-https://api.siliconflow.cn}"
MODEL_NAME="${MODEL_NAME:-deepseek-ai/DeepSeek-V3.1}"

# 显示帮助信息
show_help() {
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -i, --input-file FILE     输入文件路径 (默认: $INPUT_FILE)"
    echo "  -o, --output-dir DIR      输出目录 (默认: $OUTPUT_DIR)"
    echo "  -n, --max-samples N       最大分析样本数量 (默认: $MAX_SAMPLES)"
    echo "  -c, --max-concurrency N   最大并发数 (默认: $MAX_CONCURRENCY)"
    echo "  -k, --api-key KEY         API密钥 (默认: $API_KEY)"
    echo "  -u, --base-url URL        API基础URL (默认: $BASE_URL)"
    echo "  -m, --model-name NAME     模型名称 (默认: $MODEL_NAME)"
    echo "  -h, --help                显示此帮助信息"
    echo ""
    echo "示例:"
    echo "  $0 -n 100 -c 5"
    echo "  $0 --input-file /path/to/data.jsonl --output-dir /path/to/logs"
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -i|--input-file)
            INPUT_FILE="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -n|--max-samples)
            MAX_SAMPLES="$2"
            shift 2
            ;;
        -c|--max-concurrency)
            MAX_CONCURRENCY="$2"
            shift 2
            ;;
        -k|--api-key)
            API_KEY="$2"
            shift 2
            ;;
        -u|--base-url)
            BASE_URL="$2"
            shift 2
            ;;
        -m|--model-name)
            MODEL_NAME="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "未知选项: $1"
            show_help
            exit 1
            ;;
    esac
done

# 检查输入文件是否存在
if [[ ! -f "$INPUT_FILE" ]]; then
    echo "错误: 输入文件不存在: $INPUT_FILE"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"

echo "开始执行LLM标签分析..."
echo "输入文件: $INPUT_FILE"
echo "输出目录: $OUTPUT_DIR"
echo "最大样本数: $MAX_SAMPLES"
echo "最大并发数: $MAX_CONCURRENCY"
echo "API基础URL: $BASE_URL"
echo "模型名称: $MODEL_NAME"
echo "Python可执行: $PYTHON_BIN"
echo "Python路径: $($PYTHON_BIN -c 'import sys; print(sys.executable)')"
echo "Python版本: $($PYTHON_BIN -V 2>&1)"
echo ""

# 执行Python脚本
$PYTHON_BIN llm_tagger.py \
    --input-file "$INPUT_FILE" \
    --output-dir "$OUTPUT_DIR" \
    --max-samples "$MAX_SAMPLES" \
    --max-concurrency "$MAX_CONCURRENCY" \
    --api-key "$API_KEY" \
    --base-url "$BASE_URL" \
    --model-name "$MODEL_NAME"

echo ""
echo "LLM标签分析完成！"
echo "结果保存在: $OUTPUT_DIR"
