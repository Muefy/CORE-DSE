"""读取统一全源合成 CSV 或旧版 references/doas，保持参考与方向固定配对。"""

from utils.data.dataloader_extraction import OfflineWaveDataset, parse_direction, parse_sequence


class SeparationDataset(OfflineWaveDataset):
    """提供多参考源分离数据，references 与 doas 列中的顺序一一对应。"""

    def __init__(
        self,
        data_path=None,
        csv_path=None,
        references_column="references",
        doas_column="doas",
        dimension=3,
        require_doa=False,
        **kwargs,
    ):
        """配置参考清单、方向清单和方向维数后加载所有样本。"""
        self.references_column = str(references_column)
        self.doas_column = str(doas_column)
        self.dimension = int(dimension)
        self.require_doa = bool(require_doa)
        if self.dimension not in (2, 3):
            raise ValueError("dimension 必须为 2 或 3")
        super().__init__(data_path, csv_path, **kwargs)

    def _parse_row(self, row, uid):
        """解析全部参考路径，必要时检查每个方向与参考数量一致。"""
        if self.is_synthesis_format:
            sample = self._synthesis_row(row, uid)
            directions = sample.pop("_speaker_directions")
            sample.pop("_target_index")
            sample["doa"] = [direction[:1] if self.dimension == 2 else direction for direction in directions]
            return sample
        if not row.get(self.references_column):
            raise ValueError(f"CSV 缺少有效的 {self.references_column} 参考清单")
        values = parse_sequence(row[self.references_column], self.references_column)
        if not values or any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("references 必须包含至少一个非空路径字符串")
        references = [self._path_from_csv(value) for value in values]
        if len(set(references)) != len(references):
            raise ValueError("同一样本的 references 不能重复引用同一文件")
        count = len(references)
        scene_count = self._scene_count(row, count)
        if scene_count is None:
            scene_count = count
        if scene_count != count:
            raise ValueError("全说话人分离的参考目标数必须与场景人数一致")
        sample = {
            "uid": uid,
            "noisy_path": self.data_path / uid,
            "reference_paths": references,
            "scene_speaker_count": scene_count,
        }
        raw_directions = row.get(self.doas_column)
        if raw_directions and str(raw_directions).strip():
            directions = parse_sequence(raw_directions, self.doas_column)
            if len(directions) != count:
                raise ValueError("doas 中的方向数必须与 references 中的参考目标数一致")
            parsed = []
            for value in directions:
                # 二维方向允许写作单个方位角或长度为一的列表。
                if self.dimension == 2 and isinstance(value, (list, tuple)):
                    if len(value) != 1:
                        raise ValueError("二维 doas 中每个方向应只包含一个方位角")
                    value = value[0]
                parsed.append(parse_direction(value, self.dimension, self.doas_column))
            sample["doa"] = parsed
        elif self.require_doa:
            raise ValueError("逐 DOA 分离必须在 doas 中提供每个参考源的方向")
        return sample
