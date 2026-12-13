import numpy as np


class DecisionTreeScratch:
	def __init__(self, max_depth=5):
		self.max_depth = max_depth
		self.tree = None

	def _entropy(self, y):
		if len(y) == 0:
			return 0.0
		_, counts = np.unique(y, return_counts=True)
		probs = counts / len(y)
		probs = probs[probs > 0]
		return -np.sum(probs * np.log2(probs))

	def _information_gain(self, y, y_left, y_right):
		if len(y_left) == 0 or len(y_right) == 0:
			return 0.0
		w_left = len(y_left) / len(y)
		w_right = len(y_right) / len(y)
		return self._entropy(y) - (
			w_left * self._entropy(y_left) + w_right * self._entropy(y_right)
		)

	def _best_split(self, X, y):
		best_gain = -1.0
		best_feature = None
		best_threshold = None

		n_samples, n_features = X.shape
		for feature_idx in range(n_features):
			values = np.unique(X[:, feature_idx])
			if len(values) <= 1:
				continue
			# نقاط المنتصف بين القيم المتتالية كعتبات محتملة للتقسيم
			thresholds = (values[:-1] + values[1:]) / 2.0
			for threshold in thresholds:
				left_mask = X[:, feature_idx] <= threshold
				right_mask = ~left_mask
				gain = self._information_gain(y, y[left_mask], y[right_mask])
				if gain > best_gain:
					best_gain = gain
					best_feature = feature_idx
					best_threshold = threshold

		return best_feature, best_threshold, best_gain

	def _most_common_label(self, y):
		values, counts = np.unique(y, return_counts=True)
		return values[np.argmax(counts)]

	def _build_tree(self, X, y, depth=0):
		# شروط التوقف: نقاء كامل (إنتروبيا = 0)، بلوغ أقصى عمق، أو قلة العينات
		if (
			self._entropy(y) == 0.0
			or depth >= self.max_depth
			or len(np.unique(y)) == 1
			or len(y) <= 1
		):
			return {"leaf": True, "value": self._most_common_label(y)}

		feature_idx, threshold, gain = self._best_split(X, y)
		if feature_idx is None or gain <= 0.0:
			return {"leaf": True, "value": self._most_common_label(y)}

		left_mask = X[:, feature_idx] <= threshold
		right_mask = ~left_mask

		left_subtree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
		right_subtree = self._build_tree(X[right_mask], y[right_mask], depth + 1)

		return {
			"leaf": False,
			"feature": feature_idx,
			"threshold": threshold,
			"left": left_subtree,
			"right": right_subtree,
		}

	def fit(self, X, y):
		X = np.asarray(X)
		y = np.asarray(y)
		self.tree = self._build_tree(X, y, depth=0)
		return self

	def _predict_one(self, row, node):
		while not node["leaf"]:
			if row[node["feature"]] <= node["threshold"]:
				node = node["left"]
			else:
				node = node["right"]
		return node["value"]

	def predict(self, X):
		X = np.asarray(X)
		return np.array([self._predict_one(row, self.tree) for row in X])
