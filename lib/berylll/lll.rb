# frozen_string_literal: true


module Berylll
  class LLL
    def initialize(basis, gso, delta = 0.99)
      unless delta.is_a?(Float)
        raise TypeError, "expected Float, got #{delta.class}"
      end

      if delta <= 0.25 || delta >= 1 || delta.nan?
        raise ArgumentError, "reduction parameter is out of range"
      end

      unless basis.is_a?(Basis)
        raise TypeError, "expected Basis, got #{basis.class}"
      end

      unless gso.is_a?(GSO)
        raise TypeError, "expected GSO, got #{gso.class}"
      end

      @basis = basis
      @gso = gso
      @delta = delta
      @n = @basis.get_basis.row_count
      @m = @basis.get_basis.column_count
    end

    def each
      k = 1
      while k < @n
        (k - 1).downto(0) do |j|
          if @gso.get_mu[k, j] > 0.5 || @gso.get_mu[k, j] < 0.5
            q = @gso.get_mu[k, j].round
            @basis.axpy(-q, j, k)
            @gso.gso_update_axpy(-q, j, k)
          end
        end

        if @gso.get_bb[k] >= (@delta - @gso.get_mu[k, k - 1] * @gso.get_mu[k, k - 1]) * @gso.get_bb[k - 1]
          k += 1
        else
          @basis.swap(k, k - 1)
          @gso.gso_update_swap(k)

          if k > 2
            k -= 1
          else
            k = 1
          end
        end

        yield @basis, @gso if block_given?
      end
    end

    def reduce(&block)
      each(&block)
    end
  end
end
